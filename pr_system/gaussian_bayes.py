"""Gaussian Bayes classifier per pixel + channel-count test   (PR project, section 5.2, RQ2)

Classifier (Duda, Hart & Stork ch. 2-3): each class (slump / background) is a multivariate Gaussian with
its maximum-likelihood mean and covariance; the discriminant of class i is
    g_i(x) = -1/2 (x - mu_i)^T Sigma_i^-1 (x - mu_i) - 1/2 ln|Sigma_i| + ln P(w_i)
and the output is the log posterior ratio  g_slump(x) - g_bg(x)  (= logit of P(slump | x)).
  * mu, Sigma are exact ML estimates from ALL valid pixels of the TRAINING regions (no sampling);
  * P(slump) = fraction of slump pixels among those pixels (the true, rare prior).
Two decision rules are reported:
  * Bayes minimum-error rule:  P(slump | x) > 0.5   (logit > 0)
  * threshold tuned on the VALIDATION regions for the best pixel IoU (then applied unchanged to test).

Whole sensors: the same criterion J(S) for the channels of each sensor together (Sentinel-2, Sentinel-1, DEM).

Channel-count test (Hughes phenomenon): the channels are ordered by greedy forward selection with the
multivariate Fisher criterion J(S) = d^T S_W^-1 d, S_W = (Sigma_bg + Sigma_slump) / 2 (as in band_ranking.py,
here computed from the exact training statistics), and the classifier is refitted on the best k channels
for k = 1 .. 15.

Data: data_fixed (20 m bands repaired), same preprocessing as data_utils.read_chip (thesis repo); split by region (UTM zone):
train = NW Canada + northern Taymyr, val = Alaska North Slope + Chukotka, test = Lena, Yakutia, Gydan,
western Taymyr. Training uses pixels valid in all 15 channels. On val / test a pixel is classified if the
channels in use are valid there; otherwise it is labelled background (e.g. cloud-masked Sentinel-2 pixels
when optical channels are used). Every pixel of every chip counts in the metrics.

Metrics (val and test): pixel IoU, precision, recall, F1 (pooled over all pixels of the split);
slump level (8-connected components per chip): a slump is found if any predicted pixel overlaps it, a
predicted region is a false alarm if it overlaps no slump; slump recall / precision / F1 and recall by
size tercile (tercile limits from the test slump sizes).

Run (needs rasterio, scipy, matplotlib):
    python gaussian_bayes.py
Outputs (--out, default: this folder): gaussian_bayes_results.json (with the per-chip IoU at the best k, for the
Wilcoxon tests against the U-Net), gaussian_bayes_k.csv, gaussian_bayes_k.png
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import rasterio
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
S2_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
NAMES = S2_NAMES + ["NDVI", "VV", "VH", "slope", "rel.elev"]
C = len(NAMES)
REGION_OF_EPSG = {32607: "train", 32608: "train", 32611: "train", 32647: "train", 32648: "train",
                  32604: "val", 32601: "val", 32602: "val",
                  32651: "test", 32652: "test", 32643: "test", 32644: "test", 32645: "test"}
EIGHT = np.ones((3, 3), int)
# repaired patches: data_fixed/ in the repository root
DEFAULT_DATA = os.path.join(os.path.dirname(HERE), "data_fixed")

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=DEFAULT_DATA, help="folder with the repaired patches (data_fixed)")
ap.add_argument("--out", default=HERE)
args = ap.parse_args()


NO_OFFSET_P1 = 600


def s2_offsets(src):
    """DN offset (1000.0 or 0.0) of every Sentinel-2 scene, keyed by (acquisition time, EPSG).

    L2A products from processing baseline 04.00 on store DN = 10000 * reflectance + 1000; older products have no
    offset, and this data mixes both. The files carry no processing metadata, so the offset is detected per scene:
    without it, dark surfaces put the blue band (B02) far below 1000; with it, hardly any valid value is below 1000.
    A scene whose 1st percentile of valid B02 values is below NO_OFFSET_P1 has no offset.
    """
    b02 = {}
    for f in sorted(glob.glob(os.path.join(src, "*", "S2", "*.tif"))):
        with rasterio.open(f) as r:
            s2 = r.read()
            scene = (os.path.basename(f).split("_")[0], r.crs.to_epsg())
        b02.setdefault(scene, []).append(s2[0][(s2 > 0).all(0)])
    offsets = {}
    for scene, v in b02.items():
        v = np.concatenate(v)
        offsets[scene] = 0.0 if v.size and np.percentile(v, 1) < NO_OFFSET_P1 else 1000.0
    print("Sentinel-2 scenes without the +1000 offset:",
          sorted(s for s, o in offsets.items() if o == 0) or "none", flush=True)
    return offsets


OFFSETS = s2_offsets(args.src)


def read_chip(split_dir, name):
    """All 15 channels (H x W x 15), validity of each value, mask (H x W bool). Same as data_utils.read_chip (thesis repo)."""
    with rasterio.open(os.path.join(split_dir, "S2", name)) as r:
        s2 = r.read().astype(np.float32)
        scene = (name.split("_")[0], r.crs.to_epsg())
    with rasterio.open(os.path.join(split_dir, "S1", name)) as r:
        s1 = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "DEM", name)) as r:
        dem = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "Masks", name)) as r:
        y = r.read(1) > 0
    s2_ok = (s2 > 0).all(0)                                   # cloud-masked pixels are 0 in every band
    refl = (s2 - OFFSETS[scene]) / 10000.0                     # L2A, offset 1000 or 0 per scene, scale 10000
    den = refl[6] + refl[2]
    ndvi = np.clip((refl[6] - refl[2]) / np.where(np.abs(den) < 1e-6, 1e-6, den), -1, 1)
    dem[1] = dem[1] / 300.0 - 50.0                            # relative elevation in metres
    x = np.concatenate([refl, ndvi[None], s1, dem])
    ok = np.isfinite(x)
    ok[:11] &= s2_ok
    x[~ok] = 0
    return x.transpose(1, 2, 0), ok.transpose(1, 2, 0), y


# ---------------------------------------------------------------- split by region
chips = {"train": [], "val": [], "test": []}
for f in sorted(glob.glob(os.path.join(args.src, "*", "S2", "*.tif"))):
    with rasterio.open(f) as r:
        epsg = r.crs.to_epsg()
    chips[REGION_OF_EPSG[epsg]].append((os.path.dirname(os.path.dirname(f)), os.path.basename(f)))
print("chips:", {k: len(v) for k, v in chips.items()}, flush=True)

# ---------------------------------------------------------------- exact ML statistics on training regions
t0 = time.time()
n = np.zeros(2)
s = np.zeros((2, C))
ss = np.zeros((2, C, C))
for split_dir, name in chips["train"]:
    x, ok, y = read_chip(split_dir, name)
    valid = ok.all(-1)
    for c, sel in ((0, valid & ~y), (1, valid & y)):
        xs = x[sel].astype(np.float64)
        n[c] += len(xs)
        s[c] += xs.sum(0)
        ss[c] += xs.T @ xs
mu = s / n[:, None]
cov = ss / n[:, None, None] - mu[:, :, None] * mu[:, None, :]       # ML covariance (1/n)
prior = n / n.sum()
print(f"training pixels: background {int(n[0]):,}  slump {int(n[1]):,}  P(slump) = {prior[1]:.5f}"
      f"   ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- Fisher forward selection (all 15 channels)
def fisher(idx):
    d = mu[1, idx] - mu[0, idx]
    sw = (cov[0][np.ix_(idx, idx)] + cov[1][np.ix_(idx, idx)]) / 2
    return float(d @ np.linalg.solve(sw, d))


order, remaining, J = [], list(range(C)), []
while remaining:
    best = max(remaining, key=lambda j: fisher(order + [j]))
    order.append(best)
    remaining.remove(best)
    J.append(fisher(order))
print("forward-selection order:", " ".join(f"{NAMES[j]}({v:.3f})" for j, v in zip(order, J)), flush=True)

# Fisher criterion of whole sensors (section 5.2): J(S) of each sensor's channels together
SENSORS = {"Sentinel-2 (10 bands)": S2_NAMES, "Sentinel-2 + NDVI": S2_NAMES + ["NDVI"],
           "Sentinel-1 (VV, VH)": ["VV", "VH"], "DEM (slope, rel. elevation)": ["slope", "rel.elev"],
           "Sentinel-1 + DEM": ["VV", "VH", "slope", "rel.elev"], "all 15 channels": NAMES}
J_SENSORS = {k: fisher([NAMES.index(c) for c in v]) for k, v in SENSORS.items()}
print("Fisher J of whole sensors:", "; ".join(f"{k} {v:.3f}" for k, v in J_SENSORS.items()), flush=True)

# ---------------------------------------------------------------- load val + test chips into memory
data = {}
for split in ("val", "test"):
    N = len(chips[split])
    X = np.zeros((N, 256, 256, C), np.float32)
    OK = np.zeros((N, 256, 256, C), bool)
    Y = np.zeros((N, 256, 256), bool)
    for i, (split_dir, name) in enumerate(chips[split]):
        X[i], OK[i], Y[i] = read_chip(split_dir, name)
    data[split] = (X, OK, Y)
    missing = (~OK.all(-1) & Y).sum() / max(Y.sum(), 1)
    print(f"{split}: {N} chips, slump pixels {Y.mean():.3%}, slump pixels with a missing channel {missing:.1%}",
          flush=True)

# slump size terciles from the test set
sizes = []
for yy in data["test"][2]:
    lab, k = ndimage.label(yy, EIGHT)
    if k:
        sizes.append(np.bincount(lab.ravel())[1:])
sizes = np.concatenate(sizes)
TERC = np.quantile(sizes, [1 / 3, 2 / 3])
print(f"test slumps: {len(sizes)}, size tercile limits (pixels): {TERC[0]:.0f}, {TERC[1]:.0f}", flush=True)


# ---------------------------------------------------------------- classifier, threshold, metrics
def logits(X, OK, idx, chunk=16):
    """log P(slump|x) - log P(bg|x) for every pixel; -inf where a used channel is missing."""
    pr, ld, m = [], [], []
    for c in (0, 1):
        S = cov[c][np.ix_(idx, idx)]
        pr.append(np.linalg.inv(S))
        ld.append(np.linalg.slogdet(S)[1])
        m.append(mu[c, idx])
    const = -0.5 * (ld[1] - ld[0]) + np.log(prior[1] / prior[0])
    out = np.empty(X.shape[:3], np.float32)
    for a in range(0, len(X), chunk):
        x = X[a:a + chunk][..., idx].astype(np.float64).reshape(-1, len(idx))
        maha = [np.einsum("ij,jk,ik->i", x - m[c], pr[c], x - m[c]) for c in (0, 1)]
        g = -0.5 * maha[1] + 0.5 * maha[0] + const
        g[~OK[a:a + chunk][..., idx].all(-1).ravel()] = -np.inf
        out[a:a + chunk] = g.reshape(out[a:a + chunk].shape)
    return out


def best_threshold(l, y):
    """Logit threshold with the best pooled IoU (predict slump where logit > threshold)."""
    l, y = l.ravel(), y.ravel()
    o = np.argsort(-l, kind="stable")
    l, y = l[o], y[o]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    iou = tp / (y.sum() + fp)
    nxt = np.append(l[1:], -np.inf)
    cut = np.isfinite(l) & (l > nxt)                          # cut only between different values
    i = int(np.flatnonzero(cut)[np.argmax(iou[cut])])
    return float((l[i] + nxt[i]) / 2 if np.isfinite(nxt[i]) else l[i] - 1.0)


def metrics(pred, Y):
    tp = int((pred & Y).sum()); fp = int((pred & ~Y).sum()); fn = int((~pred & Y).sum())
    found, size_all, n_pred, n_fa = [], [], 0, 0
    for p, yy in zip(pred, Y):
        lab, k = ndimage.label(yy, EIGHT)
        if k:
            size_all.append(np.bincount(lab.ravel(), minlength=k + 1)[1:])
            found.append(np.bincount(lab[p].ravel(), minlength=k + 1)[1:] > 0)
        plab, pk = ndimage.label(p, EIGHT)
        if pk:
            n_pred += pk
            n_fa += int((~(np.bincount(plab[yy].ravel(), minlength=pk + 1)[1:] > 0)).sum())
    found, size_all = np.concatenate(found), np.concatenate(size_all)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    s_rec = found.mean()
    s_prec = (n_pred - n_fa) / max(n_pred, 1)
    terc = np.digitize(size_all, TERC, right=True)            # 0 small, 1 medium, 2 large
    return {"pixel_iou": tp / max(tp + fp + fn, 1), "pixel_precision": prec, "pixel_recall": rec,
            "pixel_f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "slumps": int(len(found)), "slump_recall": float(s_rec), "predicted_regions": n_pred,
            "false_alarms": n_fa, "slump_precision": s_prec,
            "slump_f1": 2 * s_prec * s_rec / max(s_prec + s_rec, 1e-12),
            "recall_small": float(found[terc == 0].mean()), "recall_medium": float(found[terc == 1].mean()),
            "recall_large": float(found[terc == 2].mean())}


rows = []
print(f"\n{'k':>3} {'added':>9} {'tau_val':>9} | {'val IoU':>7} {'test IoU':>8} {'test F1':>7} "
      f"{'slump R':>7} {'slump P':>7} {'FA':>6} | Bayes p>0.5: {'val IoU':>7} {'test IoU':>8}", flush=True)
for k in range(1, C + 1):
    idx = order[:k]
    lv = logits(*data["val"][:2], idx)
    lt = logits(*data["test"][:2], idx)
    thr = best_threshold(lv, data["val"][2])
    row = {"k": k, "added": NAMES[order[k - 1]], "channels": [NAMES[j] for j in idx], "fisher_J": J[k - 1],
           "logit_threshold": thr, "tau_posterior": float(1 / (1 + np.exp(-thr)))}
    for rule, t in (("tuned", thr), ("bayes", 0.0)):
        row[rule] = {"val": metrics(lv > t, data["val"][2]), "test": metrics(lt > t, data["test"][2])}
    rows.append(row)
    tv, tb = row["tuned"], row["bayes"]
    print(f"{k:3d} {NAMES[order[k - 1]]:>9} {row['tau_posterior']:9.4f} | {tv['val']['pixel_iou']:7.4f} "
          f"{tv['test']['pixel_iou']:8.4f} {tv['test']['pixel_f1']:7.4f} {tv['test']['slump_recall']:7.3f} "
          f"{tv['test']['slump_precision']:7.3f} {tv['test']['false_alarms']:6d} | "
          f"{tb['val']['pixel_iou']:20.4f} {tb['test']['pixel_iou']:8.4f}", flush=True)
    del lv, lt

best = max(rows, key=lambda r: r["tuned"]["val"]["pixel_iou"])
print(f"\nbest k on validation: {best['k']} ({', '.join(best['channels'])})  "
      f"val IoU {best['tuned']['val']['pixel_iou']:.4f}  test IoU {best['tuned']['test']['pixel_iou']:.4f}")
print("test metrics at best k:", json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                              for k, v in best["tuned"]["test"].items()}))

# per-chip IoU at the best k, for the paired Wilcoxon tests against the U-Net (matched by chip name)
per_chip = {"k": best["k"], "names": {s: [name for _, name in chips[s]] for s in ("val", "test")}}
for split in ("val", "test"):
    X, OK, Y = data[split]
    l = logits(X, OK, order[:best["k"]])
    for rule, t in (("tuned", best["logit_threshold"]), ("bayes", 0.0)):
        pred = l > t
        per_chip.setdefault(rule, {})[split] = ((pred & Y).sum((1, 2)) / np.maximum((pred | Y).sum((1, 2)), 1)).tolist()
    del l

# ---------------------------------------------------------------- save
os.makedirs(args.out, exist_ok=True)
json.dump({"source": args.src, "chips": {k: len(v) for k, v in chips.items()},
           "training_pixels": {"background": int(n[0]), "slump": int(n[1])}, "prior_slump": prior[1],
           "channel_names": NAMES, "forward_selection_order": [NAMES[j] for j in order],
           "test_size_tercile_limits_px": TERC.tolist(), "best_k_on_val": best["k"], "per_k": rows,
           "per_chip_iou_best_k": per_chip, "fisher_sensors": J_SENSORS},
          open(os.path.join(args.out, "gaussian_bayes_results.json"), "w"), indent=2)

with open(os.path.join(args.out, "gaussian_bayes_k.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    keys = list(rows[0]["tuned"]["test"])
    w.writerow(["k", "added_channel", "fisher_J", "tau_posterior", "val_pixel_iou"] + [f"test_{c}" for c in keys]
               + ["bayes05_val_pixel_iou", "bayes05_test_pixel_iou"])
    for r in rows:
        w.writerow([r["k"], r["added"], round(r["fisher_J"], 4), r["tau_posterior"],
                    round(r["tuned"]["val"]["pixel_iou"], 4)]
                   + [round(v, 4) if isinstance(v, float) else v for v in r["tuned"]["test"].values()]
                   + [round(r["bayes"]["val"]["pixel_iou"], 4), round(r["bayes"]["test"]["pixel_iou"], 4)])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"
ks = [r["k"] for r in rows]
val = [r["tuned"]["val"]["pixel_iou"] for r in rows]
test = [r["tuned"]["test"]["pixel_iou"] for r in rows]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
for v, col, lab in ((val, BLUE, "validation regions"), (test, ORANGE, "test regions")):
    ax.plot(ks, v, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab, zorder=3)
    ax.annotate(lab, (ks[-1], v[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                color=TEXT, fontsize=9)
b = best["k"] - 1
ax.annotate(f"best on val: k = {best['k']}\nval {val[b]:.3f} / test {test[b]:.3f}", (ks[b], val[b]),
            xytext=(0, 14), textcoords="offset points", ha="center", va="bottom", color=TEXT, fontsize=8)
ax.set_xticks(ks)
ax.set_xticklabels([f"{k}\n+{r['added']}" for k, r in zip(ks, rows)], fontsize=7, color=TEXT2)
ax.set_xlim(0.5, C + 2.3)
ax.set_ylim(0, max(val + test) * 1.3)
ax.set_xlabel("number of channels k (added in Fisher forward-selection order)", color=TEXT2, fontsize=9)
ax.set_ylabel("pixel IoU (threshold tuned on val)", color=TEXT2, fontsize=9)
ax.set_title("Gaussian Bayes classifier: pixel IoU vs number of channels", color=TEXT, fontsize=10, loc="left")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.tick_params(axis="y", colors=TEXT2, labelsize=8)
ax.tick_params(axis="x", length=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#bbbbbb")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "gaussian_bayes_k.png"))
print("saved to", args.out)
