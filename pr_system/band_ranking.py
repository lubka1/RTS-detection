"""Which input channels separate thaw slumps from background best?  (PR project, RQ2 / section 5.2)

For every pixel the features are the 10 Sentinel-2 bands (surface reflectance), Sentinel-1 VV and VH
(dB) and the two ArcticDEM channels (slope, relative elevation). Two analyses:

1. Univariate Fisher score per channel:   J = (mu_slump - mu_bg)^2 / (var_slump + var_bg)
2. Greedy forward selection with the multivariate Fisher criterion. For a set of channels S,
       J(S) = (m1 - m0)^T  S_W^-1  (m1 - m0),     S_W = (Sigma0 + Sigma1) / 2
   (the squared Mahalanobis distance between the class means = the Fisher criterion of the best
   LDA direction). At each step the channel that increases J(S) most is added, so a channel that
   only repeats information already chosen (e.g. B8A after B8) gains little.

Pixels: all slump pixels plus a random sample of background pixels per patch (class means and
covariances do not depend on the sampling ratio). Pixels that are cloud-masked (B02 = 0) or
invalid in any sensor are dropped.

Usage:
    python band_ranking.py                       # all patches in data_fixed whose 20 m bands are filled
    python band_ranking.py --prefixes-file train_prefixes.txt   # only training regions (after the split)
"""
import argparse
import glob
import os

import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
# repaired patches: data_fixed/ in the repository root
DATA = os.path.join(os.path.dirname(HERE), "data_fixed")
S2_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
NAMES = S2_NAMES + ["NDVI", "S1 VV", "S1 VH", "DEM slope", "DEM rel. elevation"]
BG_PER_PATCH = 3000
rng = np.random.default_rng(0)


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


def load_pixels(prefixes=None):
    X0, X1, used = [], [], 0
    offsets = s2_offsets(DATA)
    for s2_path in sorted(glob.glob(os.path.join(DATA, "*", "S2", "*.tif"))):
        name = os.path.basename(s2_path)
        if prefixes is not None and name.split("_")[0] not in prefixes:
            continue
        split_dir = os.path.dirname(os.path.dirname(s2_path))
        with rasterio.open(s2_path) as r:
            s2 = r.read().astype(np.float64)
            scene = (name.split("_")[0], r.crs.to_epsg())
        if not s2[3].any():                      # 20 m bands not repaired yet
            continue
        with rasterio.open(os.path.join(split_dir, "S1", name)) as r:
            s1 = r.read().astype(np.float64)
        with rasterio.open(os.path.join(split_dir, "DEM", name)) as r:
            dem = r.read().astype(np.float64)
        with rasterio.open(os.path.join(split_dir, "Masks", name)) as r:
            mask = r.read(1) > 0
        refl = (s2 - offsets[scene]) / 10000.0   # L2A, offset 1000 or 0 per scene, scale 10000
        dem[1] = dem[1] / 300.0 - 50.0           # relative elevation in metres
        # (B08 - B04) / (B08 + B04) from reflectance; dark pixels (water, shadow) can sit just below the
        # offset, which makes the denominator ~0, so NDVI is clipped to its valid range [-1, 1]
        ndvi = np.clip((refl[6] - refl[2]) / np.where(np.abs(refl[6] + refl[2]) < 1e-6, 1e-6, refl[6] + refl[2]), -1, 1)
        feats = np.concatenate([refl, ndvi[None], s1, dem]).reshape(len(NAMES), -1).T
        valid = (s2[0].ravel() > 0) & np.isfinite(feats).all(axis=1) & (s2.reshape(10, -1) > 0).all(axis=0)
        m = mask.ravel()
        X1.append(feats[valid & m])
        bg = np.flatnonzero(valid & ~m)
        X0.append(feats[rng.choice(bg, size=min(BG_PER_PATCH, bg.size), replace=False)])
        used += 1
    return np.concatenate(X0), np.concatenate(X1), used


def fisher_univariate(X0, X1):
    return (X1.mean(0) - X0.mean(0)) ** 2 / (X1.var(0) + X0.var(0))


def fisher_multivariate(X0, X1, idx):
    d = X1[:, idx].mean(0) - X0[:, idx].mean(0)
    Sw = (np.cov(X0[:, idx], rowvar=False) + np.cov(X1[:, idx], rowvar=False)) / 2
    Sw = np.atleast_2d(Sw)
    return float(d @ np.linalg.solve(Sw, d))


def forward_selection(X0, X1, candidates):
    chosen, out = [], []
    remaining = list(candidates)
    while remaining:
        best = max(remaining, key=lambda j: fisher_multivariate(X0, X1, chosen + [j]))
        chosen.append(best)
        remaining.remove(best)
        out.append((NAMES[best], fisher_multivariate(X0, X1, chosen)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DATA, help="folder with the repaired patches (data_fixed)")
    ap.add_argument("--prefixes-file", help="text file with one scene prefix per line (e.g. training regions)")
    args = ap.parse_args()
    DATA = args.src
    prefixes = None
    if args.prefixes_file:
        prefixes = {l.strip() for l in open(args.prefixes_file) if l.strip()}

    X0, X1, used = load_pixels(prefixes)
    print(f"patches used: {used}   slump pixels: {len(X1)}   background pixels (sampled): {len(X0)}\n")

    J = fisher_univariate(X0, X1)
    print("1) Fisher score per channel (higher = separates slumps better on its own)")
    for i in np.argsort(-J):
        print(f"   {NAMES[i]:20s} {J[i]:.3f}   slump mean {X1[:, i].mean():8.3f}   background mean {X0[:, i].mean():8.3f}")

    for title, cand in [("Sentinel-2 bands only", range(10)), ("Sentinel-2 bands + NDVI", range(11)),
                        ("all channels incl. NDVI", range(len(NAMES)))]:
        print(f"\n2) Forward selection, {title} (J = multivariate Fisher criterion of the chosen set)")
        prev = 0.0
        for k, (name, j) in enumerate(forward_selection(X0, X1, cand), 1):
            print(f"   {k:2d}. + {name:20s} J = {j:.3f}   (gain {j - prev:+.3f})")
            prev = j
