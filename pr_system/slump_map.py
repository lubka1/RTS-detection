"""Pattern-recognition system (PR project, section 8): Sentinel patch or scene -> calibrated slump map with its IoU.

Steps, the same as in the final test evaluation (test_evaluation.py), so the numbers agree with it:
  1. chips: one or more patches (--chips), every chip of one or more Sentinel-2 scenes (--scene), or a whole region
     split (--split); read and standardised exactly as in training (data_utils.ChipDataset)
  2. U-Net scores: every model (default: the 6 seeds of the final model, early fusion, focal + Dice) predicts the
     logit of each pixel, with test-time augmentation (mean probability over the 8 flips / 90 degree rotations,
     export_logits.predict_logits), rounded to float16 as in export_logits.py
  3. ensemble: mean probability over the models (one model: its own score)
  4. calibration: p = sigmoid(z / T), with the temperature T fitted on the validation chips
     (decision_baseline_val.json from decision_analysis.py, "fit_all_val" of the matching variant)
  5. decision rule (--rule), thresholds from the same json, nothing fitted on the chips themselves:
        tau*       p > tau* = J* / (1 + J*)   (default: the system chosen on validation)
        p > 0.5    Bayes minimum-error rule
        tuned      threshold with the best validation IoU
        per image  tau of each chip from its own calibrated probabilities (Nowozin 2014; needs no labels)
     and the spatially coherent versions of section 5.6 (smooth_decision.py; needs PyMaxflow), fitted for the
     6-seed ensemble with TTA only, with beta and lambda from smooth_results.json:
        tau* + smooth       min-cut with the validation lambda and a smoothness weight beta between 4-neighbours
        per image + smooth  Dinkelbach with min-cut on each chip's own probabilities
  6. output in --out, one set of files per scene:
        <scene>_slumps.tif        uint8 GeoTIFF: 1 = slump, 0 = background, 255 = outside the chips
        <scene>_probability.tif   float32 GeoTIFF: calibrated slump probability, -1 outside the chips
        <scene>_chips.csv         per chip: threshold used, slump / predicted pixels, IoU
     Neighbouring chips overlap. There the probability is the mean over the chips covering the pixel, and the pixel
     is a slump if at least half of those chips decide so. The metrics are computed per chip, as in the evaluation.
     The chips' masks give the IoU: pixel IoU, precision, recall, slumps found and false-alarm regions are printed
     per scene and over all chips.

--scores uses the scores already saved by export_logits.py (<run>/logits_<split>_tta.npz) instead of running the
models: no GPU and no weights needed, and the maps are identical. Only val and test chips are exported.

Run from the repository root (needs the thesis environment; with --scores only numpy, scipy, rasterio, matplotlib):
    python pr_system/slump_map.py --scene 20200817T010354                 # one scene, with the 6 models
    python pr_system/slump_map.py --chips 20200817T010354_12.tif --rule "p > 0.5"
    python pr_system/slump_map.py --split test --scores                  # whole test region, from exported scores
"""
import argparse
import csv
import glob
import json
import os
import sys
import warnings

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import special

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)                 # data_utils, utils, export_logits (imported only when the models run)
sys.path.insert(0, HERE)                 # decision_analysis

import decision_analysis as da           # noqa: E402  (Truth, metrics, j_star: the same code as the evaluation)

RULES = ["tau*", "p > 0.5", "tuned", "per image", "tau* + smooth", "per image + smooth"]


def ens(zs):
    """Mean probability over runs, back to float16 logits (as in decision_analysis.py and test_evaluation.py)."""
    p = np.mean([special.expit(z.astype(np.float32)) for z in zs], axis=0)
    return special.logit(np.clip(p, 1e-7, 1 - 1e-7)).astype(np.float16)


def select(names_by_split, chips, scenes, split):
    """Chosen chip names per split, in the order of names_by_split."""
    out = {}
    for s, names in names_by_split.items():
        keep = [n for n in names
                if (split and s == split) or (chips and n in chips) or (scenes and n.split("_")[0] in scenes)]
        if keep:
            out[s] = keep
    found = {n for v in out.values() for n in v}
    if chips and set(chips) - found:
        raise SystemExit(f"chips not found{' among the exported (val / test) chips' if names_by_split.keys() <= {'val', 'test'} else ''}: "
                         f"{sorted(set(chips) - found)}")
    if scenes and set(scenes) - {n.split('_')[0] for n in found}:
        raise SystemExit(f"scenes not found: {sorted(set(scenes) - {n.split('_')[0] for n in found})}")
    if not out:
        raise SystemExit("no chips selected (give --chips, --scene or --split)")
    return out


def scores_from_models(runs, sel, data_dir, tta):
    """float16 logits (n, H, W) per run and the masks, by running the models on the chosen chips."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import data_utils
    import export_logits as ex
    import utils
    import tensorflow.keras as keras

    zs, masks = [], None
    for run in runs:
        r = json.load(open(os.path.join(run, "result.json")))
        model, z, m = None, [], []
        for split, names in sel.items():
            ds = data_utils.ChipDataset(split, r["fusion"], r["channels"], None, data_dir)
            if model is None:
                sizes = ds.input_sizes
                N, M = (sizes[0], None) if r["fusion"] == "early" else (sizes[1], sizes[0])
                full = utils.load_model(r["fusion"], N, M, model_path=os.path.join(run, "best.weights.h5"),
                                        transfer_learning=False, input_channels=ds.inputs, strategy=r.get("strategy"),
                                        attention=r.get("attention"), backbone=r.get("backbone", "resnet50"))
                model = keras.Model(full.inputs, full.get_layer("final_conv").output)
                predict = lambda x: np.asarray(model(x, training=False))[..., 0].astype(np.float32)
            pos = {n: i for i, n in enumerate(ds.ids)}
            for start in range(0, len(names), 8):
                items = [ds[pos[n]] for n in names[start:start + 8]]
                if r["fusion"] == "early":
                    x = np.stack([x for x, _ in items])
                else:
                    x = [np.stack([x[k] for x, _ in items]) for k in range(len(ds.inputs))]
                z.append(ex.predict_logits(predict, x, tta).astype(np.float16))
                m.append(np.stack([y for _, y in items])[..., 0] > 0.5)
        zs.append(np.concatenate(z))
        masks = np.concatenate(m)
        print(f"[OK] {os.path.basename(run)}: {len(zs[-1])} chips{' with TTA' if tta else ''}", flush=True)
        keras.backend.clear_session()
    return zs, masks


def scores_from_files(runs, sel, tta):
    """float16 logits (n, H, W) per run and the masks, from the files saved by export_logits.py."""
    zs, masks = [], None
    for run in runs:
        z, m = [], []
        for split, names in sel.items():
            d = np.load(os.path.join(run, f"logits_{split}{'_tta' if tta else ''}.npz"))
            pos = {str(n): i for i, n in enumerate(d["names"])}
            idx = [pos[n] for n in names]
            z.append(d["logits"][idx])
            m.append(d["mask"][idx].astype(bool))
        zs.append(np.concatenate(z))
        if masks is not None and not np.array_equal(masks, np.concatenate(m)):
            raise SystemExit(f"{run}: masks differ from the other runs")
        masks = np.concatenate(m)
    return zs, masks


def chip_files(data_dir):
    """{chip name: path of its Sentinel-2 file}, for the georeference."""
    files = {}
    for f in glob.glob(os.path.join(data_dir, "*", "S2", "*.tif")):
        n = os.path.basename(f)
        if n in files:
            raise SystemExit(f"chip name {n} appears in more than one folder of {data_dir}")
        files[n] = f
    return files


def write_scene(out, scene, names, p, pred, s2_file):
    """Mosaic the chips of one scene into the slump-map and probability GeoTIFFs.

    The chips of a scene can lie far apart (the mosaic spans the whole Sentinel-2 tile), so the files are written
    chip by chip: for each chip, the chips overlapping it give the mean probability and the votes in its window.
    A pixel covered by several chips gets the same value from each of them, so the order does not matter.
    Returns the number of slump pixels and of pixels inside the chips in the map."""
    geo = []
    for n in names:
        with rasterio.open(s2_file[n]) as r:
            geo.append((r.bounds, r.res, r.crs, r.height, r.width))
    res, crs = geo[0][1], geo[0][2]
    if any(g[1] != res or g[2] != crs for g in geo):
        raise SystemExit(f"{scene}: chips differ in resolution or coordinate system")
    left, top = min(g[0].left for g in geo), max(g[0].top for g in geo)
    right, bottom = max(g[0].right for g in geo), min(g[0].bottom for g in geo)
    W, H = int(round((right - left) / res[0])), int(round((top - bottom) / res[1]))
    win = []                                                     # (row, col, height, width) of every chip
    for b, _, _, h, w in geo:
        c, r = (b.left - left) / res[0], (top - b.top) / res[1]
        if abs(c - round(c)) > 0.01 or abs(r - round(r)) > 0.01:
            raise SystemExit(f"{scene}: chips are not on one pixel grid")
        win.append((int(round(r)), int(round(c)), h, w))

    profile = dict(driver="GTiff", height=H, width=W, count=1, crs=crs, transform=from_origin(left, top, *res),
                   compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    f_map, f_prob = os.path.join(out, f"{scene}_slumps.tif"), os.path.join(out, f"{scene}_probability.tif")
    with rasterio.open(f_map, "w", dtype="uint8", nodata=255, **profile) as dm, \
            rasterio.open(f_prob, "w", dtype="float32", nodata=-1, **profile) as dp:
        for r, c, h, w in win:
            p_sum, votes, cover = np.zeros((h, w)), np.zeros((h, w)), np.zeros((h, w))
            for j, (rj, cj, hj, wj) in enumerate(win):
                r0, r1, c0, c1 = max(r, rj), min(r + h, rj + hj), max(c, cj), min(c + w, cj + wj)
                if r0 >= r1 or c0 >= c1:
                    continue
                here = (slice(r0 - r, r1 - r), slice(c0 - c, c1 - c))
                there = (slice(r0 - rj, r1 - rj), slice(c0 - cj, c1 - cj))
                p_sum[here] += p[j][there]
                votes[here] += pred[j][there]
                cover[here] += 1
            window = Window(c, r, w, h)
            dm.write((votes >= 0.5 * cover).astype(np.uint8), 1, window=window)
            dp.write((p_sum / cover).astype(np.float32), 1, window=window)

    n_slump = n_in = 0
    with rasterio.open(f_map) as dm:
        for _, window in dm.block_windows(1):
            a = dm.read(1, window=window)
            n_slump += int((a == 1).sum())
            n_in += int((a != 255).sum())
    return n_slump, n_in


def report(label, pred, mask):
    """One line of metrics for a set of chips (the same metrics as the evaluation)."""
    if not mask.any():
        return f"{label}: no slump in the masks; {int(pred.sum())} pixels predicted as slump"
    truth = da.Truth(mask)
    with warnings.catch_warnings():                       # recall of a size class with no slump here: nan
        warnings.simplefilter("ignore", RuntimeWarning)
        m = da.metrics(pred, truth)
    n = len(truth.size_class)
    return (f"{label}: pixel IoU {m['iou']:.3f}, precision {m['precision']:.3f}, recall {m['recall']:.3f}; "
            f"slumps found {round(m['slump_recall'] * n)} / {n}; "
            f"false-alarm regions {int(m['false_alarm_regions'])} / {int(m['predicted_regions'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", nargs="+", help="chip file names, e.g. 20200817T010354_12.tif")
    ap.add_argument("--scene", nargs="+", help="Sentinel-2 acquisition id(s), e.g. 20200817T010354: all their chips")
    ap.add_argument("--split", choices=["train", "val", "test"], help="every chip of a region split")
    ap.add_argument("--runs", nargs="+", default=[os.path.join(REPO, "runs_noblur", "early_all_tl_lr3e-04_s?")],
                    help="run folders or glob patterns (default: the 6 seeds of the final model)")
    ap.add_argument("--decision", default=os.path.join(HERE, "decision_baseline_val.json"),
                    help="validation fit of these runs from decision_analysis.py")
    ap.add_argument("--rule", choices=RULES, default="tau*")
    ap.add_argument("--smooth", default=os.path.join(HERE, "smooth_results.json"),
                    help="beta and lambda of the smooth rules, from smooth_decision.py")
    ap.add_argument("--no-tta", action="store_true", help="without test-time augmentation")
    ap.add_argument("--scores", action="store_true", help="use the exported scores instead of running the models")
    ap.add_argument("--data", default=os.path.join(REPO, "data_fixed"), help="folder with the repaired patches")
    ap.add_argument("--out", default="slump_maps", help="output folder")
    args = ap.parse_args()

    runs = sorted({os.path.normpath(r) for pat in args.runs for r in glob.glob(pat) if os.path.isdir(r)})
    if not runs:
        raise SystemExit(f"no run folders match {args.runs}")
    tta = not args.no_tta
    variant = ("ensemble" if len(runs) > 1 else "single") + (" + TTA" if tta else "")
    vj = json.load(open(args.decision))
    fitted = [x["run"] for x in vj["runs"]]
    names_run = [os.path.basename(r) for r in runs]
    if variant.startswith("ensemble"):
        if names_run != fitted:
            raise SystemExit(f"the runs {names_run} are not the runs fitted in {args.decision}: {fitted}")
        fit = vj["results"][variant][0]["fit_all_val"]
    else:
        if names_run[0] not in fitted:
            raise SystemExit(f"{names_run[0]} is not among the runs fitted in {args.decision}")
        fit = vj["results"][variant][fitted.index(names_run[0])]["fit_all_val"]
    T = fit["T"]
    smooth = args.rule.endswith("+ smooth")
    if smooth:
        sj = json.load(open(args.smooth))
        if variant != "ensemble + TTA" or names_run != sj["runs"]:
            raise SystemExit(f"the smooth rules are fitted for the ensemble with TTA of {sj['runs']} only")
        beta, lam = sj["rules"][args.rule]["beta"], sj["rules"][args.rule]["lambda"]

    s2_file = chip_files(args.data)
    if args.scores:
        names_by_split = {}
        for split in ("val", "test"):
            f = os.path.join(runs[0], f"logits_{split}{'_tta' if tta else ''}.npz")
            if os.path.exists(f):
                names_by_split[split] = [str(n) for n in np.load(f)["names"]]
        sel = select(names_by_split, args.chips, args.scene, args.split)
        zs, mask = scores_from_files(runs, sel, tta)
    else:
        import data_utils
        listed = data_utils.list_chips(args.data)
        sel = select({s: [n for _, n in listed[s]] for s in ("train", "val", "test")}, args.chips, args.scene, args.split)
        zs, mask = scores_from_models(runs, sel, args.data, tta)
    names = [n for v in sel.values() for n in v]

    # ensemble, calibration, decision (as in test_evaluation.evaluate)
    z16 = ens(zs) if len(zs) > 1 else zs[0]
    n = len(z16)
    to_z = lambda q: T * special.logit(np.clip(q, 1e-12, 1 - 1e-12))
    z = z16.astype(np.float32)
    p = special.expit(z / T)
    if smooth:                                            # section 5.6, as in smooth_decision.py
        import smooth_decision as sd
        p64 = special.expit(z16.astype(np.float64) / T)
        if args.rule == "tau* + smooth":
            pred = np.array([sd.cut(q, lam, beta) for q in p64])
            tau = np.full(n, np.nan)
            how = f"beta = {beta}, lambda = {lam:.4f} from validation"
        else:
            res = [sd.dinkelbach([q], beta) for q in p64]
            pred = np.array([r[1][0] for r in res])
            tau = np.full(n, np.nan)
            how = f"beta = {beta}, lambda of each chip {min(r[0] for r in res):.3f} - {max(r[0] for r in res):.3f}"
    else:
        if args.rule == "per image":
            codes = z16.view(np.uint16).reshape(n, -1)
            tau = np.array([da.j_star(np.bincount(codes[c], minlength=65536).astype(np.int64), T)[1]
                            for c in range(n)])
            how = f"per-chip thresholds {tau.min():.3f} - {tau.max():.3f}, median {np.median(tau):.3f}"
        else:
            tau = np.full(n, 0.5 if args.rule == "p > 0.5" else fit["tuned"] if args.rule == "tuned" else fit["tau*"])
            how = f"threshold on p: {tau[0]:.3f}"
        thr = np.zeros(n) if args.rule == "p > 0.5" else to_z(tau)
        pred = z > thr[:, None, None]

    os.makedirs(args.out, exist_ok=True)
    print(f"{len(runs)} model(s), {variant}, T = {T:.3f}, rule {args.rule} ({how})")
    scene_of = np.array([nm.split("_")[0] for nm in names])
    for scene in sorted(set(scene_of)):
        idx = np.flatnonzero(scene_of == scene)
        n_slump, n_in = write_scene(args.out, scene, [names[i] for i in idx], p[idx], pred[idx], s2_file)
        with open(os.path.join(args.out, f"{scene}_chips.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["chip", "threshold_p", "slump_pixels", "predicted_pixels", "iou"])
            for i in idx:
                tp, union = int((pred[i] & mask[i]).sum()), int((pred[i] | mask[i]).sum())
                w.writerow([names[i], "" if np.isnan(tau[i]) else f"{tau[i]:.4f}", int(mask[i].sum()), int(pred[i].sum()),
                            f"{tp / union:.4f}" if union else ""])
        print(report(f"  {scene} ({len(idx)} chips; map: {n_slump} of {n_in} pixels slump)", pred[idx], mask[idx]))
    if len(set(scene_of)) > 1:
        print(report(f"all {n} chips", pred, mask))
    print(f"wrote {{scene}}_slumps.tif, {{scene}}_probability.tif and {{scene}}_chips.csv in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
