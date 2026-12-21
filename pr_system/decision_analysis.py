"""Error analysis, calibration and decision rules for the U-Net   (PR project, sections 5.1, 5.3, 5.4; RQ1, RQ3)

Input: the scores exported by export_logits.py (thesis repo) for each training run, in runs_noblur/ next to this
script (PR folder) or in the repository root (script in pr_system/ of the thesis repo):
    runs_noblur/<run>/logits_val.npz       logits (n, 256, 256) float16, mask (n, 256, 256) uint8, names (n,)
    runs_noblur/<run>/logits_val_tta.npz   the same with test-time augmentation (mean over 8 flips / rotations)
    runs_noblur/<run>/result.json          run settings (seed, best_val_iou from training)
Only the validation chips are used; the test chips stay untouched until the final evaluation.

Score variants
  single           each run on its own (reported as mean +- sd over the runs, i.e. the seeds)
  single + TTA     each run, mean probability over the 8 flips / 90 degree rotations
  ensemble         mean probability over the runs
  ensemble + TTA   mean over the runs of the TTA probabilities

Calibration (5.3; Guo et al. 2017): temperature scaling p = sigmoid(z / T), with T minimising the negative
log-likelihood of the validation pixels. Expected calibration error (ECE) with 15 equal-width bins of p.

Decision rules (5.4), all on the calibrated probability p:
  p > 0.5     Bayes minimum-error rule (temperature scaling does not change it: z / T > 0  <=>  z > 0)
  tuned       the threshold with the best pixel IoU on the validation chips
  tau*        tau* = J* / (1 + J*), where J* is the largest expected IoU, approximated by
                  J(S) = sum_{i in S} p_i / (|S| + sum_{i not in S} p_i),
              over all validation pixels (needs no labels). By Dinkelbach's argument the best S is {p > tau*};
              the script checks this numerically.
  per image   the same maximisation of J(S) for each chip on its own (Nowozin 2014)

Honest validation scores: T, the tuned threshold and J* are fitted on the very chips they would be scored on,
which flatters them. Every rule is therefore also scored by leave-one-scene-out cross-validation: for each
validation scene (one acquisition), T, the threshold and J* are fitted on the chips of the other scenes and applied
to the chips of this scene, and the metrics are computed once over all chips. Both are reported ("fit on all val"
and "scene CV"). The values fitted on all validation chips are the ones to apply to the test set (saved in the json).

Metrics: pixel IoU, precision, recall, F1 (pooled over all pixels); mean IoU per chip; slump level (8-connected
components per chip, as in gaussian_bayes.py): a slump is found if any predicted pixel overlaps it (Yang et al. 2023)
or, stricter, if at least 50% of its pixels are predicted; a predicted region is a false alarm if it overlaps no
slump; recall by slump size with the size limits of gaussian_bayes.py (<= 19, 20-71, > 71 pixels).

Error analysis (5.1, RQ1), for the rule p > 0.5: probabilities of the missed slump pixels (raw and calibrated,
calibrated with the scene-CV temperature), and for every missed slump its highest pixel probability.

Run (needs numpy, scipy, matplotlib):
    python decision_analysis.py
    python decision_analysis.py "runs_noblur/<other runs>_s?" --name lovasz
Outputs (--out, default: this folder): decision_<name>_val.json, decision_<name>_val.csv and four figures
decision_<name>_{missed,reliability,threshold,size}.png
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy import ndimage, optimize, special

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# run folders (runs_noblur/...) live next to this script in the PR folder, or in the repository root when the
# script is in the thesis repo (pr_system/)
RUNS_ROOT = HERE if os.path.isdir(os.path.join(HERE, "runs_noblur")) else os.path.dirname(HERE)
EIGHT = np.ones((3, 3), int)
SIZE_LIMITS = (19, 71)            # gaussian_bayes.py: terciles of the test slump sizes (pixels), np.digitize right=True
SIZE_NAMES = ["small (<= 19 px)", "medium (20-71 px)", "large (> 71 px)"]
ECE_BINS = 15                     # Guo et al. (2017)
MISS_EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
RULES = ["p > 0.5", "tuned", "tau*", "per image"]
VARIANTS = ["single", "single + TTA", "ensemble", "ensemble + TTA"]

# Every logit is one of the 65536 float16 values, so counts per value summarise a set of pixels exactly.
CODES = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
FINITE = np.isfinite(CODES)


# ------------------------------------------------------------------ fitting (on summed per-value counts)
def fit_temperature(pos, tot):
    """T minimising the NLL of p = sigmoid(z / T); pos / tot: slump / all pixel counts per float16 value."""
    keep = (tot > 0) & FINITE
    z, pos, neg = CODES[keep], pos[keep], (tot - pos)[keep]
    nll = lambda log_t: float((pos * np.logaddexp(0, -z / np.exp(log_t)) + neg * np.logaddexp(0, z / np.exp(log_t))).sum())
    res = optimize.minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def tune_threshold(pos, tot, T):
    """Threshold on the calibrated p with the best pooled pixel IoU (predict p > t)."""
    keep = (tot > 0) & FINITE
    order = np.argsort(-CODES[keep])
    z, tp, n = CODES[keep][order], np.cumsum(pos[keep][order]), np.cumsum(tot[keep][order])
    iou = tp / (pos.sum() + (n - tp))                       # predict the k highest values: union = all slump + false pos
    k = int(np.argmax(iou))
    z_cut = (z[k] + z[k + 1]) / 2 if k + 1 < len(z) else z[k] - 1.0
    return float(special.expit(z_cut / T))


def j_star(tot, T):
    """J* = max_S J(S) over threshold sets of p = sigmoid(z / T), and tau* = J* / (1 + J*)."""
    keep = (tot > 0) & FINITE
    p, w = special.expit(CODES[keep] / T), tot[keep].astype(np.float64)
    order = np.argsort(-p)
    p, w = p[order], w[order]
    s, k_cum = np.cumsum(w * p), np.cumsum(w)
    J = s / (k_cum + s[-1] - s)
    k = int(np.argmax(J))
    jstar = float(J[k])
    tau = jstar / (1 + jstar)
    # Dinkelbach: the best set is exactly {p > tau*} (up to values tied with tau*)
    assert p[k] >= tau * (1 - 1e-9) and (k + 1 == len(p) or p[k + 1] <= tau * (1 + 1e-9)), "J* set != {p > tau*}"
    return jstar, tau


# ------------------------------------------------------------------ metrics
class Truth:
    """Ground-truth slumps: 8-connected components per chip, their sizes and size classes."""

    def __init__(self, mask):
        self.mask = mask
        self.lab, self.sizes = [], []
        for m in mask:
            lab, k = ndimage.label(m, EIGHT)
            self.lab.append(lab)
            self.sizes.append(np.bincount(lab.ravel(), minlength=k + 1)[1:])
        self.size_class = np.digitize(np.concatenate(self.sizes), SIZE_LIMITS, right=True)


def metrics(pred, truth):
    mask = truth.mask
    tp_c = (pred & mask).sum((1, 2))
    fp_c = (pred & ~mask).sum((1, 2))
    fn_c = (~pred & mask).sum((1, 2))
    tp, fp, fn = int(tp_c.sum()), int(fp_c.sum()), int(fn_c.sum())
    found_any, found_half, n_pred, n_false = [], [], 0, 0
    for c in range(len(pred)):
        size = truth.sizes[c]
        cover = np.bincount(truth.lab[c][pred[c]], minlength=len(size) + 1)[1:]
        found_any.append(cover > 0)
        found_half.append(cover >= 0.5 * size)
        plab, kp = ndimage.label(pred[c], EIGHT)
        if kp:
            hit = np.bincount(plab[mask[c]], minlength=kp + 1)[1:] > 0
            n_pred += kp
            n_false += int((~hit).sum())
    found_any, found_half = np.concatenate(found_any), np.concatenate(found_half)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn)
    s_rec = float(found_any.mean())
    s_prec = (n_pred - n_false) / n_pred if n_pred else float("nan")
    out = {"iou": tp / (tp + fp + fn), "precision": prec, "recall": rec,
           "f1": 2 * tp / (2 * tp + fp + fn), "chip_iou": float(np.mean(tp_c / (tp_c + fp_c + fn_c))),
           "slump_recall": s_rec, "slump_recall_50": float(found_half.mean()), "slump_precision": s_prec,
           "slump_f1": 2 * s_prec * s_rec / (s_prec + s_rec) if n_pred else float("nan"),
           "predicted_regions": n_pred, "false_alarm_regions": n_false}
    for i, name in enumerate(["small", "medium", "large"]):
        out[f"slump_recall_{name}"] = float(found_any[truth.size_class == i].mean())
    return {k: float(v) for k, v in out.items()}


def calibration_bins(pos, tot, T):
    """Per bin of p = sigmoid(z / T): pixel count, sum of p, number of slump pixels."""
    keep = (tot > 0) & FINITE
    p = special.expit(CODES[keep] / T)
    b = np.minimum((p * ECE_BINS).astype(int), ECE_BINS - 1)
    return np.stack([np.bincount(b, tot[keep], ECE_BINS), np.bincount(b, tot[keep] * p, ECE_BINS),
                     np.bincount(b, pos[keep], ECE_BINS)])


def ece(bins):
    return float(np.abs(bins[2] - bins[1]).sum() / bins[0].sum())


def iou_curve(pos, tot, T, grid):
    """Pooled pixel IoU of the rule p > t for every t in grid (p = sigmoid(z / T))."""
    keep = (tot > 0) & FINITE
    order = np.argsort(CODES[keep])
    z, cpos, ctot = CODES[keep][order], np.cumsum(pos[keep][order]), np.cumsum(tot[keep][order])
    i = np.searchsorted(z, T * special.logit(grid), side="right")      # values <= cut are predicted background
    below_pos = np.where(i > 0, cpos[np.maximum(i - 1, 0)], 0)
    below_tot = np.where(i > 0, ctot[np.maximum(i - 1, 0)], 0)
    tp, fp = cpos[-1] - below_pos, (ctot[-1] - below_tot) - (cpos[-1] - below_pos)
    return tp / (cpos[-1] + fp)


def miss_bins(p, w):
    b = np.clip(np.searchsorted(MISS_EDGES, p, side="right") - 1, 0, len(MISS_EDGES) - 2)
    return np.bincount(b, w, len(MISS_EDGES) - 1)


# ------------------------------------------------------------------ one score array
def analyse(z16, truth, scenes, grid):
    n = len(z16)
    z = z16.astype(np.float32)
    codes = z16.view(np.uint16).reshape(n, -1)
    tot = np.stack([np.bincount(codes[c], minlength=65536) for c in range(n)]).astype(np.int64)
    pos = np.stack([np.bincount(codes[c][truth.mask[c].ravel()], minlength=65536) for c in range(n)]).astype(np.int64)

    def fit(idx):
        T = fit_temperature(pos[idx].sum(0), tot[idx].sum(0))
        jst, tau = j_star(tot[idx].sum(0), T)
        return {"T": T, "tuned": tune_threshold(pos[idx].sum(0), tot[idx].sum(0), T), "J*": jst, "tau*": tau}

    def thresholds(f, idx):
        """z thresholds (predict z > threshold) of every rule for the chips idx, and the per-image tau."""
        tau_img = np.array([j_star(tot[c], f["T"])[1] for c in idx])
        return {"p > 0.5": np.zeros(len(idx)), "tuned": np.full(len(idx), f["T"] * special.logit(f["tuned"])),
                "tau*": np.full(len(idx), f["T"] * special.logit(f["tau*"])),
                "per image": f["T"] * special.logit(tau_img)}, tau_img

    every = np.arange(n)
    fit_all = fit(every)
    thr_all, tau_img_all = thresholds(fit_all, every)
    thr_cv = {r: np.empty(n) for r in RULES}
    T_cv = np.empty(n)
    bins_cv = np.zeros((3, ECE_BINS))
    folds = {}
    for s in np.unique(scenes):
        test = np.flatnonzero(scenes == s)
        f = fit(np.flatnonzero(scenes != s))
        folds[str(s)] = f
        t, _ = thresholds(f, test)
        for r in RULES:
            thr_cv[r][test] = t[r]
        T_cv[test] = f["T"]
        bins_cv += calibration_bins(pos[test].sum(0), tot[test].sum(0), f["T"])

    out = {"fit_all_val": fit_all, "per_image_tau_all_val": {"median": float(np.median(tau_img_all)),
                                                            "min": float(tau_img_all.min()), "max": float(tau_img_all.max())},
           "folds": folds, "metrics": {"fit on all val": {}, "scene CV": {}}}
    for r in RULES:
        out["metrics"]["fit on all val"][r] = metrics(z > thr_all[r][:, None, None], truth)
        out["metrics"]["scene CV"][r] = metrics(z > thr_cv[r][:, None, None], truth)

    # calibration
    P, N = pos.sum(0), tot.sum(0)
    b_raw, b_all = calibration_bins(P, N, 1.0), calibration_bins(P, N, fit_all["T"])
    out["ece"] = {"raw": ece(b_raw), "fit on all val": ece(b_all), "scene CV": ece(bins_cv)}
    out["reliability"] = {"raw": b_raw.tolist(), "scene CV": bins_cv.tolist()}
    out["iou_curve"] = iou_curve(P, N, fit_all["T"], grid).tolist()

    # error analysis at p > 0.5: missed slump pixels (z <= 0) and the highest probability of every missed slump
    low = (CODES <= 0) & FINITE
    miss_raw = miss_bins(special.expit(CODES[low]), P[low])
    miss_cal = np.zeros(len(MISS_EDGES) - 1)
    for s in np.unique(scenes):
        test = np.flatnonzero(scenes == s)
        Ps = pos[test].sum(0)
        miss_cal += miss_bins(special.expit(CODES[low] / folds[str(s)]["T"]), Ps[low])
    zmax, Tmax = [], []
    for c in range(n):
        k = len(truth.sizes[c])
        if k:
            zmax.append(np.asarray(ndimage.maximum(z[c], truth.lab[c], np.arange(1, k + 1)), np.float64))
            Tmax.append(np.full(k, T_cv[c]))
    zmax, Tmax = np.concatenate(zmax), np.concatenate(Tmax)
    missed = zmax <= 0
    out["missed"] = {"pixels": int(miss_raw.sum()), "slump_pixels": int(P.sum()),
                     "pixel_share_raw": (miss_raw / miss_raw.sum()).tolist(),
                     "pixel_share_calibrated": (miss_cal / miss_cal.sum()).tolist(),
                     "slumps": int(missed.sum()), "slumps_total": int(len(zmax)),
                     "slump_share_raw_max_p": (miss_bins(special.expit(zmax[missed]), np.ones(missed.sum()))
                                               / max(missed.sum(), 1)).tolist(),
                     "slump_share_calibrated_max_p": (miss_bins(special.expit(zmax[missed] / Tmax[missed]),
                                                                np.ones(missed.sum())) / max(missed.sum(), 1)).tolist()}
    return out


# ------------------------------------------------------------------ main
def mean_sd(values):
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", default=["runs_noblur/early_all_tl_lr3e-04_s?"],
                    help="run folders or glob patterns (default: the 6 early-fusion baseline runs)")
    ap.add_argument("--name", default="baseline", help="name used in the output files")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    runs = sorted({os.path.normpath(r) for p in args.runs for r in glob.glob(os.path.join(RUNS_ROOT, p) if not os.path.isabs(p) else p)
                   if os.path.isdir(r)})
    if not runs:
        raise SystemExit(f"no run folders match {args.runs}")
    names = mask = None
    scores = {"plain": [], "tta": []}
    info = []
    for r in runs:
        res = json.load(open(os.path.join(r, "result.json")))
        info.append({"run": os.path.basename(r), "seed": res["seed"], "best_val_iou_training": res["best_val_iou"]})
        for kind, suffix in (("plain", ""), ("tta", "_tta")):
            f = os.path.join(r, f"logits_val{suffix}.npz")
            if not os.path.exists(f):
                scores[kind].append(None)
                continue
            d = np.load(f)
            if names is None:
                names, mask = d["names"], d["mask"].astype(bool)
            elif not (np.array_equal(d["names"], names) and np.array_equal(d["mask"].astype(bool), mask)):
                raise SystemExit(f"{f}: chips or masks differ from the other runs")
            scores[kind].append(d["logits"])
    if any(s is None for s in scores["plain"]):
        raise SystemExit("every run needs logits_val.npz")
    has_tta = all(s is not None for s in scores["tta"])

    truth = Truth(mask)
    scenes = np.array([str(n).split("_")[0] for n in names])
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    n_size = np.bincount(truth.size_class, minlength=3)
    print(f"{len(runs)} runs, {len(names)} validation chips from {len(np.unique(scenes))} scenes, "
          f"{len(truth.size_class)} slumps (small / medium / large: {n_size[0]} / {n_size[1]} / {n_size[2]}), "
          f"{int(mask.sum())} slump pixels ({mask.mean():.2%})", flush=True)

    def ens(zs):
        p = np.mean([special.expit(z.astype(np.float32)) for z in zs], axis=0)
        return special.logit(np.clip(p, 1e-7, 1 - 1e-7)).astype(np.float16)

    results = {}
    results["single"] = [analyse(z, truth, scenes, grid) for z in scores["plain"]]
    if has_tta:
        results["single + TTA"] = [analyse(z, truth, scenes, grid) for z in scores["tta"]]
    results["ensemble"] = [analyse(ens(scores["plain"]), truth, scenes, grid)]
    if has_tta:
        results["ensemble + TTA"] = [analyse(ens(scores["tta"]), truth, scenes, grid)]
    variants = [v for v in VARIANTS if v in results]

    # check: single runs at p > 0.5 reproduce the training scores
    for i, r in zip(info, results["single"]):
        i["iou_p05_here"] = r["metrics"]["scene CV"]["p > 0.5"]["iou"]
    print("check, IoU at p > 0.5 vs training: " + ", ".join(
        f"s{i['seed']} {i['iou_p05_here']:.4f}/{i['best_val_iou_training']:.4f}" for i in info))

    # ---------------- tables
    def cell(v, key, mode="scene CV", rule="p > 0.5", fmt="{:.3f}"):
        vals = [r["metrics"][mode][rule][key] for r in results[v]]
        m, s = mean_sd(vals)
        return fmt.format(m) + (f" +- {s:.3f}" if len(vals) > 1 else "         ")

    print("\n=== 1. ensemble and TTA, rule p > 0.5 (no fitting involved) ===")
    print(f"  {'variant':16s} {'pixel IoU':>16s} {'recall':>16s} {'precision':>16s} {'slump recall':>16s}")
    for v in variants:
        print(f"  {v:16s} " + " ".join(f"{cell(v, k):>16s}" for k in ("iou", "recall", "precision", "slump_recall")))

    print("\n=== 2. calibration (temperature scaling, T fitted on all val; ECE with 15 bins) ===")
    print(f"  {'variant':16s} {'T':>16s} {'ECE raw':>18s} {'ECE fit on all val':>20s} {'ECE scene CV':>18s}")
    for v in variants:
        Ts = mean_sd([r["fit_all_val"]["T"] for r in results[v]])
        e = [mean_sd([r["ece"][k] for r in results[v]]) for k in ("raw", "fit on all val", "scene CV")]
        sd = len(results[v]) > 1
        f = lambda ms, d=4: f"{ms[0]:.{d}f}" + (f" +- {ms[1]:.{d}f}" if sd else "")
        print(f"  {v:16s} {f(Ts, 2):>16s} {f(e[0]):>18s} {f(e[1]):>20s} {f(e[2]):>18s}")

    print("\n=== 3. decision rules (thresholds on the calibrated p, fitted on all val; metrics by scene CV) ===")
    for v in variants:
        print(f"\n  {v}")
        print(f"    {'rule':10s} {'threshold':>16s} {'IoU fit all':>16s} {'IoU scene CV':>16s} {'recall':>16s} "
              f"{'precision':>16s} {'chip IoU':>16s} {'slump rec.':>16s} {'slump rec.50':>16s} {'slump prec.':>16s}")
        for rule in RULES:
            if rule == "p > 0.5":
                th = "0.500"
            elif rule == "per image":
                th = "median " + "{:.3f}".format(np.mean([r["per_image_tau_all_val"]["median"] for r in results[v]]))
            else:
                ms = mean_sd([r["fit_all_val"][rule] for r in results[v]])
                th = f"{ms[0]:.3f}" + (f" +- {ms[1]:.3f}" if len(results[v]) > 1 else "")
            print(f"    {rule:10s} {th:>16s} {cell(v, 'iou', 'fit on all val', rule):>16s} "
                  + " ".join(f"{cell(v, k, 'scene CV', rule):>16s}" for k in
                             ("iou", "recall", "precision", "chip_iou", "slump_recall", "slump_recall_50", "slump_precision")))
        js = mean_sd([r["fit_all_val"]["J*"] for r in results[v]])
        print(f"    J* (expected IoU at the tau* set, all val) = {js[0]:.3f}" + (f" +- {js[1]:.3f}" if len(results[v]) > 1 else ""))

    print("\n=== 4. recall by slump size (slump found if any pixel predicted; scene CV) ===")
    print(f"  {'variant':16s} {'rule':10s} " + " ".join(f"{s:>20s}" for s in SIZE_NAMES))
    for v in variants:
        for rule in RULES:
            print(f"  {v:16s} {rule:10s} " + " ".join(f"{cell(v, f'slump_recall_{k}', 'scene CV', rule):>20s}"
                                                  for k in ("small", "medium", "large")))

    print("\n=== 5. error analysis, rule p > 0.5 (single runs, mean +- sd over seeds) ===")
    labels = [f"{a:.2f}-{b:.2f}" for a, b in zip(MISS_EDGES[:-1], MISS_EDGES[1:])]
    for v in [x for x in ("single", "ensemble + TTA") if x in results]:
        rs = results[v]
        m_pix = mean_sd([r["missed"]["pixels"] / r["missed"]["slump_pixels"] for r in rs])
        m_slu = mean_sd([r["missed"]["slumps"] / r["missed"]["slumps_total"] for r in rs])
        print(f"\n  {v}: missed slump pixels {m_pix[0]:.1%}, missed slumps {m_slu[0]:.1%} of {rs[0]['missed']['slumps_total']}")
        print(f"    {'p of the missed':18s} " + " ".join(f"{l:>14s}" for l in labels))
        for key, lab in (("pixel_share_raw", "pixels, raw p"), ("pixel_share_calibrated", "pixels, calib. p"),
                         ("slump_share_raw_max_p", "slumps, max raw p"), ("slump_share_calibrated_max_p", "slumps, max cal. p")):
            arr = np.array([r["missed"][key] for r in rs])
            print(f"    {lab:18s} " + " ".join(
                f"{m:>8.1%}" + (f" +-{s:4.1%}" if len(rs) > 1 else "      ") for m, s in zip(arr.mean(0), arr.std(0, ddof=1) if len(rs) > 1 else arr[0] * 0)))
        arr = np.array([r["missed"]["pixel_share_raw"] for r in rs])[:, 3:].sum(1)
        print(f"    share of missed pixels with raw p in [0.2, 0.5]: {arr.mean():.1%}"
              + (f" +- {arr.std(ddof=1):.1%}" if len(rs) > 1 else ""))

    # ---------------- files
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"decision_{args.name}_val")
    summary = {"runs": info, "chips": len(names), "scenes": sorted(set(scenes.tolist())),
               "slumps": int(len(truth.size_class)), "slumps_per_size_class": n_size.tolist(),
               "size_limits_px": list(SIZE_LIMITS), "ece_bins": ECE_BINS, "miss_edges": MISS_EDGES.tolist(),
               "threshold_grid": grid.tolist(), "results": results}
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(results["single"][0]["metrics"]["scene CV"]["p > 0.5"].keys())
        w.writerow(["variant", "run", "rule", "evaluation", "T", "threshold"] + keys)
        for v in variants:
            for i, r in enumerate(results[v]):
                run = info[i]["run"] if len(results[v]) > 1 else "ensemble of " + str(len(runs))
                for mode in ("fit on all val", "scene CV"):
                    for rule in RULES:
                        th = {"p > 0.5": 0.5, "tuned": r["fit_all_val"]["tuned"], "tau*": r["fit_all_val"]["tau*"],
                              "per image": r["per_image_tau_all_val"]["median"]}[rule]
                        w.writerow([v, run, rule, mode, round(r["fit_all_val"]["T"], 4), round(th, 4)]
                                   + [round(r["metrics"][mode][rule][k], 5) for k in keys])
    figures(results, variants, grid, labels, args.out, args.name)
    print(f"\nwrote {stem}.json, {stem}.csv and decision_{args.name}_{{missed,reliability,threshold,size}}.png")


# ------------------------------------------------------------------ figures
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e5e5e5", "#bbbbbb"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # categorical slots 1-4 of the reference palette


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)


def legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=8, **kw)
    for t in leg.get_texts():
        t.set_color(TEXT)


def figures(results, variants, grid, labels, out, name):
    single = results["single"]
    sd = lambda a: a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1:])

    # 1. probabilities of what is missed at p > 0.5
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    x = np.arange(len(labels))
    for ax, keys, ylab, title in (
            (axes[0], ("pixel_share_raw", "pixel_share_calibrated"), "share of missed slump pixels",
             "Missed slump pixels by predicted probability"),
            (axes[1], ("slump_share_raw_max_p", "slump_share_calibrated_max_p"), "share of missed slumps",
             "Missed slumps by their highest pixel probability")):
        for j, (key, lab) in enumerate(zip(keys, ("raw p", "calibrated p"))):
            a = np.array([r["missed"][key] for r in single])
            ax.bar(x + (j - 0.5) * 0.38, a.mean(0), 0.36, yerr=sd(a), color=SERIES[j], label=lab,
                   edgecolor="white", linewidth=1, error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 2})
        ax.set_xticks(x, labels)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        style(ax, title, "probability (rule: slump if p > 0.5)", ylab)
        legend(ax)
    fig.text(0.01, 0.01, f"single runs, mean +- sd over {len(single)} seeds; validation chips", color=TEXT2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, f"decision_{name}_missed.png"))
    plt.close(fig)

    # 2. reliability diagrams (scene-CV temperature)
    panels = [v for v in ("single", "ensemble + TTA") if v in results]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), dpi=200, squeeze=False)
    for ax, v in zip(axes[0], panels):
        for j, (key, lab) in enumerate((("raw", "raw p"), ("scene CV", "calibrated p (scene CV)"))):
            b = np.sum([np.array(r["reliability"][key]) for r in results[v]], axis=0)
            ok = b[0] > 0
            conf, acc = b[1][ok] / b[0][ok], b[2][ok] / b[0][ok]
            e = float(np.abs(b[2] - b[1]).sum() / b[0].sum())
            ax.plot(conf, acc, color=SERIES[j], lw=2, marker="o", ms=5, mec="white", mew=1, label=f"{lab}, ECE {e:.4f}")
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        style(ax, f"Reliability: {v}", "mean predicted probability in bin", "observed share of slump pixels")
        ax.grid(axis="x", color=GRID, lw=0.8)
        legend(ax, loc="upper left")
    fig.text(0.01, 0.01, "15 equal-width bins; " + ("single: pixels of all seeds pooled; " if "single" in panels else "")
             + "validation chips", color=TEXT2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, f"decision_{name}_reliability.png"))
    plt.close(fig)

    # 3. IoU against the threshold on the calibrated p, with tuned and tau*
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for j, v in enumerate(panels):
        rs = results[v]
        curve = np.mean([r["iou_curve"] for r in rs], axis=0)
        ax.plot(grid, curve, color=SERIES[j], lw=2, label=v + (f" (mean of {len(rs)} seeds)" if len(rs) > 1 else ""))
        for key, marker, lab, dy, va in (("tuned", "o", "tuned", 9, "bottom"), ("tau*", "D", "tau*", -9, "top")):
            t = float(np.mean([r["fit_all_val"][key] for r in rs]))
            lab = lab + (" (mean of seeds)" if len(rs) > 1 else "")
            ax.plot([t], [np.interp(t, grid, curve)], marker=marker, ms=7, color=SERIES[j], mec="white", mew=1.5,
                    linestyle="none", zorder=3)
            ax.annotate(f"{lab} {t:.2f}", (t, np.interp(t, grid, curve)), xytext=(0, dy), ha="center", va=va,
                        textcoords="offset points", color=TEXT, fontsize=8)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.025)
    ax.axvline(0.5, color=TEXT2, lw=1, ls="--")
    ax.annotate("0.5", (0.5, 1), xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
                va="top", color=TEXT2, fontsize=8)
    ax.set_xlim(0, 1)
    style(ax, "Pixel IoU against the decision threshold (calibrated p, T fitted on all validation chips)",
          "threshold t (slump if calibrated p > t)", "pixel IoU, validation")
    legend(ax, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"decision_{name}_threshold.png"))
    plt.close(fig)

    # 4. slump recall by size and rule (single runs, scene CV)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    x = np.arange(3)
    for j, rule in enumerate(RULES):
        a = np.array([[r["metrics"]["scene CV"][rule][f"slump_recall_{k}"] for k in ("small", "medium", "large")]
                      for r in single])
        ax.bar(x + (j - 1.5) * 0.2, a.mean(0), 0.19, yerr=sd(a), color=SERIES[j], label=rule, edgecolor="white",
               linewidth=1, error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 2})
    ax.set_xticks(x, SIZE_NAMES)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    style(ax, "Slumps found, by size and decision rule (single runs, scene CV)", "slump size",
          f"share of slumps found (mean +- sd, {len(single)} seeds)")
    legend(ax, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"decision_{name}_size.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
