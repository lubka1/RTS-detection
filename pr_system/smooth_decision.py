"""Spatially coherent IoU-optimal decisions   (PR project, section 5.6, optional extension)

Objective, for the set S of slump pixels (of one chip, or of several chips together):
    R(S) = ( sum_{i in S} p_i  -  beta * B(S) ) / ( |S| + sum_{i not in S} p_i )
B(S) is the number of 4-neighbour pixel pairs with different labels (the length of the slump outlines in pixel
edges). beta = 0 gives the expected-IoU approximation J(S) of section 5.4; beta > 0 makes isolated pixels and
ragged outlines costly, so the decision favours connected slump regions.

Dinkelbach (1967): R* = max_S R(S) is the lambda for which max_S [N(S) - lambda D(S)] = 0 (N, D numerator and
denominator). Starting from a lambda_0 <= R* (R of the set p > 1/3), iterate
    S_k = argmax_S N(S) - lambda_k D(S),     lambda_{k+1} = R(S_k)
until max_S N(S) - lambda_k D(S) = 0. Each step is, up to a constant,
    argmin_S  sum_{i in S} [lambda - (1 + lambda) p_i]  +  beta * B(S),
a binary labelling with a submodular Potts term, which a minimum s-t cut solves exactly (Boykov & Kolmogorov 2004;
their max-flow code through PyMaxflow). So S is the exact maximiser of R. With beta = 0 the cut is the threshold
p > lambda / (1 + lambda), i.e. the tau* rule of section 5.4 (checked below).

Rules (both on the calibrated p of the system chosen on validation: focal + Dice, ensemble + TTA, T from validation):
  tau* + smooth        lambda fitted on all validation chips together (like J* for tau*), then one cut per chip
  per image + smooth   Dinkelbach on each chip's own probabilities (like the per-image rule), no labels
beta is chosen from BETAS for the best pooled pixel IoU on the validation chips ("fit on all val"). As in
decision_analysis.py, the whole procedure (lambda and beta) is also scored by leave-one-scene-out cross-validation
on validation ("scene CV"). The test chips are then decided once with the beta and lambda fitted on all validation
chips; paired Wilcoxon tests on per-chip IoU against the same rule with beta = 0 (tau*, per image), Holm-adjusted
over the 2 tests. Chips of one scene are close together and overlap, so these p-values are optimistic.

Input: runs_noblur/early_all_tl_lr3e-04_s?/logits_{val,test}_tta.npz (export_logits.py), decision_baseline_val.json
(T), test_results.json (check that beta = 0 reproduces the test evaluation).
Run (needs numpy, scipy, matplotlib, PyMaxflow):
    python smooth_decision.py > smooth_decision_log.txt
Outputs (--out, default: this folder): smooth_results.json, smooth_beta.png
"""
import argparse
import glob
import json
import os
import time

import maxflow
import numpy as np
from scipy import special, stats

import decision_analysis as da

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# run folders (runs_noblur/...) live next to this script in the PR folder, or in the repository root when the
# script is in the thesis repo (pr_system/)
RUNS_ROOT = HERE if os.path.isdir(os.path.join(HERE, "runs_noblur")) else os.path.dirname(HERE)
RUNS = "runs_noblur/early_all_tl_lr3e-04_s?"
BETAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
RULES = ["tau* + smooth", "per image + smooth"]
BASE = {"tau* + smooth": "tau*", "per image + smooth": "per image"}
RIGHT_DOWN = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])     # with symmetric=True: every 4-neighbour pair once


def ens(zs):
    """Mean probability over runs, back to float16 logits (as in decision_analysis.py and test_evaluation.py)."""
    p = np.mean([special.expit(z.astype(np.float32)) for z in zs], axis=0)
    return special.logit(np.clip(p, 1e-7, 1 - 1e-7)).astype(np.float16)


def load(split, runs):
    d = [np.load(os.path.join(r, f"logits_{split}_tta.npz")) for r in runs]
    if any(not np.array_equal(x["names"], d[0]["names"]) for x in d):
        raise SystemExit(f"{split}: chips differ between runs")
    return ens([x["logits"] for x in d]), d[0]["mask"].astype(bool), np.array([str(n) for n in d[0]["names"]])


def cut(p, lam, beta):
    """argmin_S sum_{i in S} [lam - (1 + lam) p_i] + beta * B(S) for one chip, exactly (min s-t cut)."""
    g = maxflow.Graph[float]()
    ids = g.add_grid_nodes(p.shape)
    if beta > 0:
        g.add_grid_edges(ids, weights=beta, structure=RIGHT_DOWN, symmetric=True)
    u = lam - (1 + lam) * p                                   # cost of labelling the pixel slump
    g.add_grid_tedges(ids, np.maximum(u, 0), np.maximum(-u, 0))  # sink side = slump
    g.maxflow()
    return g.get_grid_segments(ids)


def boundary(s):
    return int((s[:, 1:] != s[:, :-1]).sum() + (s[1:, :] != s[:-1, :]).sum())


def nd(s, p, beta):
    """Numerator and denominator of R for one chip."""
    ps = float(p[s].sum())
    return ps - beta * boundary(s), float(s.sum()) + float(p.sum()) - ps


def dinkelbach(P, beta):
    """Exact max of R over one set per chip (P: list of probability arrays, pooled ratio). Returns R*, sets, steps."""
    s0 = [p > 1 / 3 for p in P]
    N, D = map(sum, zip(*[nd(s, p, beta) for s, p in zip(s0, P)]))
    lam = N / D
    for k in range(1, 100):
        S = [cut(p, lam, beta) for p in P]
        N, D = map(sum, zip(*[nd(s, p, beta) for s, p in zip(S, P)]))
        if N - lam * D <= 1e-9 * D:                          # max_S N - lam D = 0: lam = R*, S optimal
            return lam, S, k
        lam = N / D
    raise RuntimeError("Dinkelbach did not converge")


def pooled_iou(pred, mask):
    tp = sum(int((s & m).sum()) for s, m in zip(pred, mask))
    union = sum(int((s | m).sum()) for s, m in zip(pred, mask))
    return tp / union


def chip_iou(pred, mask):
    return np.array([(s & m).sum() / max((s | m).sum(), 1) for s, m in zip(pred, mask)])


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(run, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    t0 = time.time()
    runs = sorted(r for r in glob.glob(os.path.join(RUNS_ROOT, RUNS)) if os.path.isdir(r))
    vj = json.load(open(os.path.join(HERE, "decision_baseline_val.json")))
    if [os.path.basename(r) for r in runs] != [x["run"] for x in vj["runs"]]:
        raise SystemExit("runs differ from decision_baseline_val.json")
    fit = vj["results"]["ensemble + TTA"][0]["fit_all_val"]
    T = fit["T"]

    zv, mv, nv = load("val", runs)
    zt, mt, nt = load("test", runs)
    Pv = list(special.expit(zv.astype(np.float64) / T))
    Pt = list(special.expit(zt.astype(np.float64) / T))
    scenes = np.array([n.split("_")[0] for n in nv])
    folds = [(s, np.flatnonzero(scenes != s), np.flatnonzero(scenes == s)) for s in np.unique(scenes)]
    print(f"focal + Dice, ensemble + TTA of {len(runs)} runs, T = {T:.4f}; {len(nv)} validation chips "
          f"({len(folds)} scenes), {len(nt)} test chips; betas {BETAS}", flush=True)

    # ------------------------------------------------------------ validation: every beta
    val = {r: {} for r in RULES}
    for beta in BETAS:
        lam, S, k = dinkelbach(Pv, beta)                                       # tau* + smooth, fit on all val
        fold = {}
        for s, tr, te in folds:
            lam_s, S_tr, _ = dinkelbach([Pv[i] for i in tr], beta)
            fold[s] = {"lambda": lam_s, "iou_train": pooled_iou(S_tr, [mv[i] for i in tr]),
                       "pred": [cut(Pv[i], lam_s, beta) for i in te]}
        val["tau* + smooth"][beta] = {"lambda": lam, "steps": k, "pred": S, "folds": fold}
        img = [dinkelbach([p], beta) for p in Pv]                              # per image + smooth
        val["per image + smooth"][beta] = {"lambda": [x[0] for x in img], "steps": max(x[2] for x in img),
                                           "pred": [x[1][0] for x in img]}
        print(f"  beta {beta:<5}: tau* + smooth lambda {lam:.4f} ({k} steps), val IoU "
              f"{pooled_iou(S, mv):.4f};  per image + smooth val IoU "
              f"{pooled_iou(val['per image + smooth'][beta]['pred'], mv):.4f}   [{time.time() - t0:.0f} s]", flush=True)

    # check: beta = 0 is the tau* rule with J* of decision_analysis.py
    lam0 = val["tau* + smooth"][0.0]["lambda"]
    assert abs(lam0 - fit["J*"]) < 1e-6, (lam0, fit["J*"])
    print(f"check: beta = 0 gives lambda = J* = {lam0:.6f} (decision_analysis.py: {fit['J*']:.6f})")

    # beta: fit on all val, and leave-one-scene-out CV of the whole procedure
    out = {"betas": BETAS, "T": T, "runs": [os.path.basename(r) for r in runs], "rules": {}}
    for rule in RULES:
        V = val[rule]
        curve = {b: da.metrics(np.array(V[b]["pred"]), da.Truth(mv)) for b in BETAS}
        beta_all = max(BETAS, key=lambda b: (curve[b]["iou"], -b))
        cv_pred, cv_beta = [None] * len(nv), {}
        for s, tr, te in folds:
            if rule == "tau* + smooth":
                b_s = max(BETAS, key=lambda b: (V[b]["folds"][s]["iou_train"], -b))
                for j, i in enumerate(te):
                    cv_pred[i] = V[b_s]["folds"][s]["pred"][j]
            else:
                b_s = max(BETAS, key=lambda b: (pooled_iou([V[b]["pred"][i] for i in tr], [mv[i] for i in tr]), -b))
                for i in te:
                    cv_pred[i] = V[b_s]["pred"][i]
            cv_beta[str(s)] = b_s
        cv = da.metrics(np.array(cv_pred), da.Truth(mv))
        out["rules"][rule] = {"beta": beta_all, "val_fit_all_by_beta": {str(b): curve[b] for b in BETAS},
                              "val_scene_cv": cv, "scene_cv_beta": cv_beta,
                              "lambda": V[beta_all]["lambda"] if rule == "tau* + smooth" else None,
                              "base_val_scene_cv": vj["results"]["ensemble + TTA"][0]["metrics"]["scene CV"][BASE[rule]]}
        print(f"{rule}: beta = {beta_all} (fit on all val, IoU {curve[beta_all]['iou']:.4f}); scene CV IoU "
              f"{cv['iou']:.4f} (betas per fold {sorted(set(cv_beta.values()))}) vs {BASE[rule]} scene CV IoU "
              f"{out['rules'][rule]['base_val_scene_cv']['iou']:.4f}", flush=True)

    # ------------------------------------------------------------ test, once
    tr = json.load(open(os.path.join(HERE, "test_results.json")))["results"]["baseline"]["ensemble + TTA"][0]["rules"]
    truth = da.Truth(mt)
    test_pred, tests = {}, []
    for rule in RULES:
        b = out["rules"][rule]["beta"]
        for name, beta in ((BASE[rule], 0.0), (rule, b)):
            if rule == "tau* + smooth":
                lam = val[rule][beta]["lambda"]
                test_pred[name] = [cut(p, lam, beta) for p in Pt]
            else:
                test_pred[name] = [dinkelbach([p], beta)[1][0] for p in Pt]
        base_m = da.metrics(np.array(test_pred[BASE[rule]]), truth)
        assert abs(base_m["iou"] - tr[BASE[rule]]["metrics"]["iou"]) < 1e-9, (rule, base_m["iou"])
        print(f"check: beta = 0 reproduces the test evaluation for {BASE[rule]} (IoU {base_m['iou']:.4f})")
        a, c = chip_iou(test_pred[rule], mt), chip_iou(test_pred[BASE[rule]], mt)
        d = a - c
        tests.append({"rule": rule, "vs": BASE[rule], "mean_diff": float(d.mean()), "better": int((d > 0).sum()),
                      "worse": int((d < 0).sum()), "p": float(stats.wilcoxon(a, c).pvalue) if (d != 0).any() else 1.0})
    for t, h in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = float(h)
    out["test"] = {name: da.metrics(np.array(pred), truth) for name, pred in test_pred.items()}
    out["test"]["p > 0.5"] = tr["p > 0.5"]["metrics"]
    out["test_chip_iou"] = {name: chip_iou(pred, mt).tolist() for name, pred in test_pred.items()}
    out["test_names"] = nt.tolist()
    out["tests"] = tests

    # test IoU for every beta (reported only; beta is chosen on validation)
    out["test_iou_by_beta"] = {}
    for rule in RULES:
        ious = []
        for beta in BETAS:
            if rule == "tau* + smooth":
                pred = [cut(p, val[rule][beta]["lambda"], beta) for p in Pt]
            else:
                pred = [dinkelbach([p], beta)[1][0] for p in Pt]
            ious.append(pooled_iou(pred, mt))
        out["test_iou_by_beta"][rule] = ious

    print(f"\n{len(nt)} test chips, {len(truth.size_class)} slumps")
    keys = ["iou", "precision", "recall", "slump_recall", "slump_recall_small", "slump_precision",
            "predicted_regions", "false_alarm_regions"]
    print(f"{'rule':22s}" + "".join(f"{k:>20s}" for k in keys))
    for name in ["p > 0.5", "tau*", "tau* + smooth", "per image", "per image + smooth"]:
        m = out["test"][name]
        print(f"{name:22s}" + "".join(f"{m[k]:20.4f}" if k not in ("predicted_regions", "false_alarm_regions")
                                       else f"{int(m[k]):20d}" for k in keys))
    for t in tests:
        print(f"{t['rule']} vs {t['vs']}: mean per-chip IoU {t['mean_diff']:+.4f}, better on {t['better']}, worse on "
              f"{t['worse']} chips, Wilcoxon p = {t['p']:.3g}, Holm p = {t['p_holm']:.3g}")
    for rule in RULES:
        print(f"test IoU by beta, {rule}: " + ", ".join(f"{b}: {v:.4f}" for b, v in zip(BETAS, out["test_iou_by_beta"][rule])))

    with open(os.path.join(args.out, "smooth_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    figure(out, os.path.join(args.out, "smooth_beta.png"))
    print(f"\nwrote smooth_results.json and smooth_beta.png in {args.out}  [{time.time() - t0:.0f} s]")


def figure(out, path):
    """Validation pixel IoU and false-alarm regions against beta, for both rules."""
    colors = {"tau* + smooth": "#257de0", "per image + smooth": "#c4661f"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(out["betas"]))
    for rule in RULES:
        c = out["rules"][rule]["val_fit_all_by_beta"]
        axes[0].plot(x, [c[str(b)]["iou"] for b in out["betas"]], "-o", color=colors[rule], lw=2, ms=6, label=rule)
        axes[1].plot(x, [c[str(b)]["false_alarm_regions"] for b in out["betas"]], "-o", color=colors[rule], lw=2,
                     ms=6, label=rule)
    for ax, title in zip(axes, ["Pixel IoU (validation)", "False-alarm regions (validation)"]):
        ax.set_xticks(x, [str(b) for b in out["betas"]])
        ax.set_xlabel("smoothness weight beta")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e5e5e5")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
