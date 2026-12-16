"""PR project / thesis: turn the repaired patches into normalised arrays with the region split.

Channels available (choose with --channels, default = all 15):
  Sentinel-2 L2A surface reflectance B02 B03 B04 B05 B06 B07 B08 B8A B11 B12   ((DN - offset) / 10000, offset 1000 or 0 per scene)
  NDVI                                                                          ((B08 - B04) / (B08 + B04), clipped to [-1, 1])
  Sentinel-1 VV VH (dB)
  ArcticDEM slope_deg, rel_elev_m (stored as (dh + 50) * 300)
Use the REPAIRED data (data_fixed): in the original data the six 20 m bands are copies of B08.

Split by REGION (no chip of a test region is seen in training):
  train      : north-western Canada (UTM 7N, 8N, 11N) and northern Taymyr (47N, 48N)
  validation : Alaska North Slope (4N) and Chukotka (1N, 2N)
  test       : lower Lena (51N), Yakutia (52N), Gydan (43N, 44N), western Taymyr (45N)

Normalisation: per-channel mean / standard deviation from TRAINING pixels only (not per patch), saved to
norm_stats.json so the board applies exactly the same preprocessing. Missing values (cloud-masked Sentinel-2,
no-data in S1 / DEM) are set to 0 after normalisation (= the training mean) - only in the affected channels.

Run with a Python that has rasterio (on the GPU server: the rts-tf env), e.g.
    python prepare_arrays.py --src ../data_fixed --out arrays_s2dem         --channels B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI slope_deg rel_elev_m
Outputs (--out folder): data_{train,val,test}.npz (X: N x 256 x 256 x C float32, y: N x 256 x 256 x 1 uint8),
                        norm_stats.json, split_chips.csv
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import rasterio

S2_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
ALL = S2_NAMES + ["NDVI", "VV", "VH", "slope_deg", "rel_elev_m"]
REGION_OF_EPSG = {32607: "train", 32608: "train", 32611: "train", 32647: "train", 32648: "train",
                  32604: "val", 32601: "val", 32602: "val",
                  32651: "test", 32652: "test", 32643: "test", 32644: "test", 32645: "test"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=r"C:\Users\smola\Documents\MASTER\DLcodes\Unet\data_fixed")
ap.add_argument("--channels", nargs="+", default=ALL, choices=ALL)
ap.add_argument("--out", required=True)
args = ap.parse_args()
CH = [ALL.index(c) for c in args.channels]
OUT = args.out
os.makedirs(OUT, exist_ok=True)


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
    return offsets


OFFSETS = s2_offsets(args.src)
NO_OFFSET = [f"{t}_EPSG{e}" for t, e in sorted(s for s, o in OFFSETS.items() if o == 0)]
print(f"Sentinel-2 scenes without the +1000 offset: {NO_OFFSET or 'none'}", flush=True)


def read_chip(split_dir, name):
    """All 15 channels (H x W x 15) + validity of each value + mask."""
    with rasterio.open(os.path.join(split_dir, "S2", name)) as r:
        s2 = r.read().astype(np.float32)
        scene = (name.split("_")[0], r.crs.to_epsg())
    with rasterio.open(os.path.join(split_dir, "S1", name)) as r:
        s1 = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "DEM", name)) as r:
        dem = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "Masks", name)) as r:
        y = (r.read(1) > 0).astype(np.uint8)
    s2_ok = (s2 > 0).all(0)                                   # cloud-masked pixels are 0 in every band
    refl = (s2 - OFFSETS[scene]) / 10000.0                     # offset 1000 or 0, per scene
    den = refl[6] + refl[2]
    ndvi = np.clip((refl[6] - refl[2]) / np.where(np.abs(den) < 1e-6, 1e-6, den), -1, 1)
    dem[1] = dem[1] / 300.0 - 50.0
    x = np.concatenate([refl, ndvi[None], s1, dem])
    ok = np.isfinite(x)
    ok[:11] &= s2_ok
    x[~ok] = 0
    return x.transpose(1, 2, 0)[..., CH], ok.transpose(1, 2, 0)[..., CH], y


chips = {"train": [], "val": [], "test": []}
for f in sorted(glob.glob(os.path.join(args.src, "*", "S2", "*.tif"))):
    with rasterio.open(f) as r:
        epsg = r.crs.to_epsg()
    chips[REGION_OF_EPSG[epsg]].append((os.path.dirname(os.path.dirname(f)), os.path.basename(f), epsg))

C = len(CH)
s, s2sum, n = np.zeros(C), np.zeros(C), np.zeros(C)
for split_dir, name, _ in chips["train"]:
    x, ok, _ = read_chip(split_dir, name)
    x64 = x.astype(np.float64) * ok
    s += x64.sum((0, 1)); s2sum += (x64 ** 2).sum((0, 1)); n += ok.sum((0, 1))
mean = s / n
std = np.sqrt(s2sum / n - mean ** 2)
json.dump({"channels": args.channels, "mean": mean.tolist(), "std": std.tolist(), "source": args.src,
           "s2": "reflectance = (DN - offset) / 10000, offset 1000 or 0 per scene",
           "s2_scenes_without_offset": NO_OFFSET, "rel_elev": "metres = value / 300 - 50",
           "missing": "set to 0 after normalisation", "clip": "[-8, 8] after normalisation (step 2)"},
          open(os.path.join(OUT, "norm_stats.json"), "w"), indent=2)

with open(os.path.join(OUT, "split_chips.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "chip", "epsg"])
    for split, items in chips.items():
        X = np.zeros((len(items), 256, 256, C), np.float32)
        Y = np.zeros((len(items), 256, 256, 1), np.uint8)
        for i, (split_dir, name, epsg) in enumerate(items):
            x, ok, y = read_chip(split_dir, name)
            X[i] = np.where(ok, (x - mean) / std, 0)
            Y[i, ..., 0] = y
            w.writerow([split, name, epsg])
        np.savez(os.path.join(OUT, f"data_{split}.npz"), X=X, y=Y)
        print(f"{split:5s}: {len(items):4d} chips, slump pixels {Y.mean():.2%}", flush=True)
print("channels:", args.channels)
print("mean:", np.round(mean, 4).tolist())
print("std: ", np.round(std, 4).tolist())
