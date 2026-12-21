"""Final test-set evaluation   (PR project, section 6; RQ1-RQ4)

Applies what was fitted on the validation chips to the test chips, once. Nothing is fitted on the test chips:
temperature T, the tuned threshold, J* and tau* come from decision_<name>_val.json (decision_analysis.py,
"fit_all_val"), and the Gaussian Bayes channel count and threshold from gaussian_bayes_results.json.

Models (6 seeds each; runs_noblur/<run>/logits_test.npz and logits_test_tta.npz from export_logits.py):
  baseline     focal + Dice                                   early_all_tl_lr3e-04_s?
  bce          BCE                                            early_all_tl_lr3e-04_s?_bce
  lovasz       Lovasz hinge                                   early_all_tl_lr3e-04_s?_lovasz
  lovasz_bce   Lovasz hinge + BCE                             early_all_tl_lr3e-04_s?_lovasz_bce
  lovasz_ft    Lovasz hinge, fine-tuned from the BCE runs     early_all_tl_lr1e-04_s?_lovasz_from_bce
  Gaussian Bayes classifier (gaussian_bayes.py, best channel count on validation)

Variants (single, single + TTA, ensemble, ensemble + TTA), rules (p > 0.5, tuned, tau*, per image) and metrics as
in decision_analysis.py. The per-image rule uses each test chip's own calibrated probabilities (no labels) with T
from validation. ECE on the test pixels: raw p and calibrated p (T from validation), 15 bins.

The system chosen on validation is the model / variant / rule with the highest scene-CV pixel IoU on validation.

Significance (section 6): two-sided paired Wilcoxon signed-rank tests on per-chip IoU of the 184 test chips,
alpha = 0.05 (scipy.stats.wilcoxon, chips with a zero difference dropped). For single runs the per-chip IoU is the
mean over the 6 seeds. Holm correction within each family:
  rules      tuned, tau*, per image vs p > 0.5, for each model and variant (3 tests each)
  variants   single + TTA, ensemble, ensemble + TTA vs single; focal + Dice, p > 0.5 (3 tests)
  losses     each other loss vs focal + Dice; single, p > 0.5 (4 tests)
  baseline   Gaussian Bayes (tuned threshold) vs the U-Net: focal + Dice single at p > 0.5, and the system chosen
             on validation (2 tests)
Chips of one scene are close together and not independent, so these p-values are optimistic.

Run (needs numpy, scipy, matplotlib; decision_analysis.py in the same folder):
    python test_evaluation.py > test_evaluation_log.txt
Outputs (--out, default: this folder): test_results.json, test_results.csv,
test_{threshold,size,reliability}.png
"""
import argparse
import csv
import glob
import json
import os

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
GROUPS = [("baseline", "focal + Dice", "runs_noblur/early_all_tl_lr3e-04_s?"),
          ("bce", "BCE", "runs_noblur/early_all_tl_lr3e-04_s?_bce"),
          ("lovasz", "Lovasz hinge", "runs_noblur/early_all_tl_lr3e-04_s?_lovasz"),
          ("lovasz_bce", "Lovasz hinge + BCE", "runs_noblur/early_all_tl_lr3e-04_s?_lovasz_bce"),
          ("lovasz_ft", "Lovasz, fine-tuned from BCE", "runs_noblur/early_all_tl_lr1e-04_s?_lovasz_from_bce")]
RULES, VARIANTS = da.RULES, da.VARIANTS
ALPHA = 0.05


def ens(zs):
    """Mean probability over runs, back to float16 logits (as in decision_analysis.py)."""
    p = np.mean([special.expit(z.astype(np.float32)) for z in zs], axis=0)
    return special.logit(np.clip(p, 1e-7, 1 - 1e-7)).astype(np.float16)


def evaluate(z16, f, truth, grid):
    """All rules on one score array, with T / tuned / tau* fitted on validation (f)."""
    n = len(z16)
    T = f["T"]
    to_z = lambda p: T * special.logit(np.clip(p, 1e-12, 1 - 1e-12))
    codes = z16.view(np.uint16).reshape(n, -1)
    tau_img = np.array([da.j_star(np.bincount(codes[c], minlength=65536).astype(np.int64), T)[1] for c in range(n)])
    thr = {"p > 0.5": np.zeros(n), "tuned": np.full(n, to_z(f["tuned"])), "tau*": np.full(n, to_z(f["tau*"])),
           "per image": to_z(tau_img)}
    z = z16.astype(np.float32)
    out = {"rules": {}}
    for r in RULES:
        pred = z > thr[r][:, None, None]
        tp = (pred & truth.mask).sum((1, 2))
        union = (pred | truth.mask).sum((1, 2))
        out["rules"][r] = {"metrics": da.metrics(pred, truth), "chip_iou": tp / union}
    tot = np.bincount(codes.ravel(), minlength=65536).astype(np.int64)
    pos = np.bincount(codes.ravel()[truth.mask.ravel()], minlength=65536).astype(np.int64)
    b_raw, b_cal = da.calibration_bins(pos, tot, 1.0), da.calibration_bins(pos, tot, T)
    out["ece"] = {"raw": da.ece(b_raw), "calibrated": da.ece(b_cal)}
    out["reliability"] = {"raw": b_raw.tolist(), "calibrated": b_cal.tolist()}
    out["iou_curve"] = da.iou_curve(pos, tot, T, grid).tolist()
    out["per_image_tau"] = {"median": float(np.median(tau_img)), "min": float(tau_img.min()), "max": float(tau_img.max())}
    out["fit_from_val"] = f
    return out


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(run, 1.0)
    return adj


def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    nz = int((d != 0).sum())
    p = float(stats.wilcoxon(a, b).pvalue) if nz else 1.0
    return {"mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()), "nonzero": nz, "p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)

    names = mask = None
    res, info, val_choice = {}, {}, []
    for key, label, pattern in GROUPS:
        runs = sorted(r for r in glob.glob(os.path.join(RUNS_ROOT, pattern)) if os.path.isdir(r))
        vj = json.load(open(os.path.join(HERE, f"decision_{key}_val.json")))
        if [os.path.basename(r) for r in runs] != [x["run"] for x in vj["runs"]]:
            raise SystemExit(f"{key}: runs differ from decision_{key}_val.json")
        scores = {"plain": [], "tta": []}
        for r in runs:
            for kind, suffix in (("plain", ""), ("tta", "_tta")):
                d = np.load(os.path.join(r, f"logits_test{suffix}.npz"))
                if names is None:
                    names, mask = d["names"], d["mask"].astype(bool)
                    truth = da.Truth(mask)
                elif not (np.array_equal(d["names"], names) and np.array_equal(d["mask"].astype(bool), mask)):
                    raise SystemExit(f"{r}: test chips or masks differ from the other runs")
                scores[kind].append(d["logits"])
        arrays = {"single": scores["plain"], "single + TTA": scores["tta"],
                  "ensemble": [ens(scores["plain"])], "ensemble + TTA": [ens(scores["tta"])]}
        res[key] = {v: [evaluate(z, vr["fit_all_val"], truth, grid) for z, vr in zip(arrays[v], vj["results"][v])]
                    for v in VARIANTS}
        info[key] = {"label": label, "runs": [os.path.basename(r) for r in runs]}
        for v in VARIANTS:
            for rule in RULES:
                val_iou = float(np.mean([vr["metrics"]["scene CV"][rule]["iou"] for vr in vj["results"][v]]))
                val_choice.append((val_iou, key, v, rule))
        print(f"[done] {label}: {len(runs)} runs", flush=True)

    chosen = max(val_choice)
    ch_iou, ch_key, ch_var, ch_rule = chosen
    n_size = np.bincount(truth.size_class, minlength=3)
    scenes = np.array([str(n).split("_")[0] for n in names])
    print(f"\n{len(names)} test chips from {len(np.unique(scenes))} scenes, {len(truth.size_class)} slumps "
          f"(small / medium / large: {n_size[0]} / {n_size[1]} / {n_size[2]}), {int(mask.sum())} slump pixels "
          f"({mask.mean():.2%})")
    print(f"system chosen on validation (highest scene-CV IoU {ch_iou:.3f}): {info[ch_key]['label']}, {ch_var}, {ch_rule}")

    # Gaussian Bayes
    gj = json.load(open(os.path.join(HERE, "gaussian_bayes_results.json")))
    best = gj["per_k"][gj["best_k_on_val"] - 1]
    pc = gj["per_chip_iou_best_k"]
    pos_of = {n: i for i, n in enumerate(pc["names"]["test"])}
    if sorted(pos_of) != sorted(names.tolist()):
        raise SystemExit("Gaussian Bayes test chips differ from the U-Net test chips")
    order = [pos_of[n] for n in names]
    gb = {}
    for rule in ("tuned", "bayes"):
        m = best[rule]["test"]
        chip = np.array(pc[rule]["test"])[order]
        gb[rule] = {"metrics": {"iou": m["pixel_iou"], "precision": m["pixel_precision"], "recall": m["pixel_recall"],
                                "f1": m["pixel_f1"], "chip_iou": float(chip.mean()), "slump_recall": m["slump_recall"],
                                "slump_precision": m["slump_precision"], "slump_f1": m["slump_f1"],
                                "slump_recall_small": m["recall_small"], "slump_recall_medium": m["recall_medium"],
                                "slump_recall_large": m["recall_large"]},
                    "chip_iou": chip}
    gb_label = f"Gaussian Bayes, {best['k']} channels ({', '.join(best['channels'])})"

    # ---------------- helpers
    def vals(key, v, rule, k):
        return [e["rules"][rule]["metrics"][k] for e in res[key][v]]

    def cell(key, v, rule, k):
        a = np.array(vals(key, v, rule, k), float)
        return f"{a.mean():.3f}" + (f" +- {a.std(ddof=1):.3f}" if len(a) > 1 else "         ")

    def chip_iou(key, v, rule):
        return np.mean([e["rules"][rule]["chip_iou"] for e in res[key][v]], axis=0)

    # ---------------- 1. main table
    cols = [("iou", "pixel IoU"), ("recall", "recall"), ("precision", "precision"), ("f1", "F1"),
            ("chip_iou", "chip IoU"), ("slump_recall", "slump rec."), ("slump_recall_50", "slump rec.50"),
            ("slump_precision", "slump prec."), ("slump_f1", "slump F1")]
    print("\n=== 1. test metrics (thresholds fitted on validation; single: mean +- sd over 6 seeds) ===")
    for key, label, _ in GROUPS:
        print(f"\n  {label}")
        print(f"    {'variant':16s} {'rule':10s} " + " ".join(f"{c:>16s}" for _, c in cols))
        for v in VARIANTS:
            for rule in RULES:
                mark = "  <- chosen on validation" if (key, v, rule) == (ch_key, ch_var, ch_rule) else ""
                print(f"    {v:16s} {rule:10s} " + " ".join(f"{cell(key, v, rule, k):>16s}" for k, _ in cols) + mark)
    print(f"\n  {gb_label}")
    for rule, lab in (("tuned", "tuned"), ("bayes", "p > 0.5")):
        m = gb[rule]["metrics"]
        print(f"    {'':16s} {lab:10s} " + " ".join(f"{m[k]:>16.3f}" if k in m else f"{'-':>16s}" for k, _ in cols))

    # ---------------- 2. recall by size
    print("\n=== 2. slumps found by size (any overlap) ===")
    print(f"  {'model':28s} {'variant':16s} {'rule':10s} " + " ".join(f"{s:>20s}" for s in da.SIZE_NAMES))
    for key, label, _ in GROUPS:
        for v in VARIANTS:
            for rule in RULES:
                print(f"  {label:28s} {v:16s} {rule:10s} " + " ".join(
                    f"{cell(key, v, rule, f'slump_recall_{s}'):>20s}" for s in ("small", "medium", "large")))
    for rule, lab in (("tuned", "tuned"), ("bayes", "p > 0.5")):
        m = gb[rule]["metrics"]
        print(f"  {'Gaussian Bayes':28s} {'':16s} {lab:10s} " + " ".join(
            f"{m[f'slump_recall_{s}']:>20.3f}" for s in ("small", "medium", "large")))

    # ---------------- 3. calibration
    print("\n=== 3. calibration on the test pixels (T from validation; ECE, 15 bins) ===")
    print(f"  {'model':28s} {'variant':16s} {'T (val)':>16s} {'ECE raw':>18s} {'ECE calibrated':>18s}")
    for key, label, _ in GROUPS:
        for v in VARIANTS:
            es = res[key][v]
            f = lambda a, d: f"{np.mean(a):.{d}f}" + (f" +- {np.std(a, ddof=1):.{d}f}" if len(a) > 1 else "")
            print(f"  {label:28s} {v:16s} {f([e['fit_from_val']['T'] for e in es], 2):>16s} "
                  f"{f([e['ece']['raw'] for e in es], 4):>18s} {f([e['ece']['calibrated'] for e in es], 4):>18s}")

    # ---------------- 4. significance
    tests = []

    def family(name, pairs):
        rows = [dict(wilcoxon(a, b), family=name, comparison=c) for c, a, b in pairs]
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = float(ph)
            r["significant"] = bool(ph < ALPHA)
        tests.extend(rows)
        print(f"\n  {name}")
        for r in rows:
            print(f"    {r['comparison']:62s} {r['mean_diff']:+.4f}  better/worse {r['better']:3d}/{r['worse']:3d}  "
                  f"p = {r['p']:.2g}  Holm p = {r['p_holm']:.2g}" + ("  significant" if r["significant"] else ""))

    print("\n=== 4. paired Wilcoxon signed-rank tests on per-chip IoU (184 chips; mean diff = first - second) ===")
    for key, label, _ in GROUPS:
        for v in VARIANTS:
            family(f"rules, {label}, {v}", [(f"{rule} vs p > 0.5", chip_iou(key, v, rule), chip_iou(key, v, "p > 0.5"))
                                           for rule in RULES[1:]])
    family("variants, focal + Dice, p > 0.5", [(f"{v} vs single", chip_iou("baseline", v, "p > 0.5"),
                                                chip_iou("baseline", "single", "p > 0.5")) for v in VARIANTS[1:]])
    family("losses, single, p > 0.5", [(f"{label} vs focal + Dice", chip_iou(key, "single", "p > 0.5"),
                                        chip_iou("baseline", "single", "p > 0.5")) for key, label, _ in GROUPS[1:]])
    chosen_chip = chip_iou(ch_key, ch_var, ch_rule)
    family("U-Net vs Gaussian Bayes (tuned)", [
        ("focal + Dice, single, p > 0.5 vs Gaussian Bayes", chip_iou("baseline", "single", "p > 0.5"), gb["tuned"]["chip_iou"]),
        (f"chosen system ({ch_var}, {ch_rule}) vs Gaussian Bayes", chosen_chip, gb["tuned"]["chip_iou"])])

    # ---------------- files
    os.makedirs(args.out, exist_ok=True)
    clean = {key: {v: [{"fit_from_val": e["fit_from_val"], "ece": e["ece"], "per_image_tau": e["per_image_tau"],
                        "reliability": e["reliability"], "iou_curve": e["iou_curve"],
                        "rules": {r: {"metrics": e["rules"][r]["metrics"],
                                      "chip_iou": np.round(e["rules"][r]["chip_iou"], 5).tolist()} for r in RULES}}
                       for e in res[key][v]] for v in VARIANTS} for key in res}
    out = {"chips": names.tolist(), "scenes": sorted(set(scenes.tolist())), "slumps": int(len(truth.size_class)),
           "slumps_per_size_class": n_size.tolist(), "size_limits_px": list(da.SIZE_LIMITS),
           "threshold_grid": grid.tolist(), "models": info,
           "chosen_on_validation": {"model": ch_key, "variant": ch_var, "rule": ch_rule, "val_scene_cv_iou": ch_iou},
           "gaussian_bayes": {"label": gb_label, "k": best["k"], "channels": best["channels"],
                              **{r: {"metrics": gb[r]["metrics"], "chip_iou": gb[r]["chip_iou"].tolist()} for r in gb}},
           "tests": tests, "results": clean}
    with open(os.path.join(args.out, "test_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    keys = list(res["baseline"]["single"][0]["rules"]["p > 0.5"]["metrics"].keys())
    with open(os.path.join(args.out, "test_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "run", "rule", "T_val", "threshold"] + keys)
        for key, label, _ in GROUPS:
            for v in VARIANTS:
                for i, e in enumerate(res[key][v]):
                    run = info[key]["runs"][i] if len(res[key][v]) > 1 else "ensemble of 6"
                    for rule in RULES:
                        f = e["fit_from_val"]
                        th = {"p > 0.5": 0.5, "tuned": f["tuned"], "tau*": f["tau*"],
                              "per image": e["per_image_tau"]["median"]}[rule]
                        w.writerow([label, v, run, rule, round(f["T"], 4), round(th, 4)]
                                   + [round(e["rules"][rule]["metrics"][k], 5) for k in keys])
        for rule, lab in (("tuned", "tuned"), ("bayes", "p > 0.5")):
            m = gb[rule]["metrics"]
            w.writerow([gb_label, "", "", lab, "", ""] + [round(m[k], 5) if k in m else "" for k in keys])
    figures(res, grid, args.out)
    print(f"\nwrote test_results.json, test_results.csv and test_{{threshold,size,reliability}}.png in {args.out}")


def figures(res, grid, out):
    base = res["baseline"]
    panels = ["single", "ensemble + TTA"]

    # IoU against the threshold on the test chips, with the thresholds fitted on validation
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for j, v in enumerate(panels):
        es = base[v]
        curve = np.mean([e["iou_curve"] for e in es], axis=0)
        ax.plot(grid, curve, color=da.SERIES[j], lw=2, label=v + (f" (mean of {len(es)} seeds)" if len(es) > 1 else ""))
        for key, marker, dy, va in (("tuned", "o", 9, "bottom"), ("tau*", "D", -9, "top")):
            t = float(np.mean([e["fit_from_val"][key] for e in es]))
            y = float(np.interp(t, grid, curve))
            ax.plot([t], [y], marker=marker, ms=7, color=da.SERIES[j], mec="white", mew=1.5, linestyle="none", zorder=3)
            ax.annotate(f"{key} {t:.2f}", (t, y), xytext=(0, dy), ha="center", va=va, textcoords="offset points",
                        color=da.TEXT, fontsize=8)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.025)
    ax.axvline(0.5, color=da.TEXT2, lw=1, ls="--")
    ax.set_xlim(0, 1)
    da.style(ax, "Test pixel IoU against the threshold (focal + Dice; markers: thresholds fitted on validation)",
             "threshold t (slump if calibrated p > t)", "pixel IoU, test")
    da.legend(ax, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "test_threshold.png"))
    plt.close(fig)

    # slumps found by size and rule
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    x = np.arange(3)
    for ax, v in zip(axes, panels):
        for j, rule in enumerate(RULES):
            a = np.array([[e["rules"][rule]["metrics"][f"slump_recall_{k}"] for k in ("small", "medium", "large")]
                          for e in base[v]])
            ax.bar(x + (j - 1.5) * 0.2, a.mean(0), 0.19, yerr=a.std(0, ddof=1) if len(a) > 1 else None,
                   color=da.SERIES[j], label=rule, edgecolor="white", linewidth=1,
                   error_kw={"ecolor": da.TEXT2, "elinewidth": 0.8, "capsize": 2})
        ax.set_xticks(x, da.SIZE_NAMES)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        da.style(ax, f"Slumps found on test, by size and rule: {v}", "slump size", "share of slumps found")
        da.legend(ax, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "test_size.png"))
    plt.close(fig)

    # reliability on the test pixels
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=200)
    for ax, v in zip(axes, panels):
        for j, (key, lab) in enumerate((("raw", "raw p"), ("calibrated", "calibrated p (T from validation)"))):
            b = np.sum([np.array(e["reliability"][key]) for e in base[v]], axis=0)
            ok = b[0] > 0
            e_ = float(np.abs(b[2] - b[1]).sum() / b[0].sum())
            ax.plot(b[1][ok] / b[0][ok], b[2][ok] / b[0][ok], color=da.SERIES[j], lw=2, marker="o", ms=5, mec="white",
                    mew=1, label=f"{lab}, ECE {e_:.4f}")
        ax.plot([0, 1], [0, 1], color=da.TEXT2, lw=1, ls="--", label="perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        da.style(ax, f"Reliability on test: {v}", "mean predicted probability in bin", "observed share of slump pixels")
        ax.grid(axis="x", color=da.GRID, lw=0.8)
        da.legend(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "test_reliability.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
