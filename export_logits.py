"""Save the predicted scores of trained runs, for the analysis without the GPU (calibration, decision rules, errors).

For every run folder (with result.json and best.weights.h5) and every split, writes
    <run>/logits_<split>.npz   logits  (n, 256, 256) float16   score before the sigmoid, p = sigmoid(logit)
                               mask    (n, 256, 256) uint8     true slump mask
                               names   (n,)                    chip file names, same order as data_utils
The model is rebuilt from result.json (fusion, channels, strategy, attention, backbone) and the logits are read from its last
convolution ('final_conv'), before the sigmoid, so temperature scaling can use them directly. As a check, the IoU at
p > 0.5 on the validation chips is printed next to best_val_iou from training (they should agree).

With --tta (test-time augmentation) every chip is also predicted in its 8 flipped / rotated versions (the same
transforms as the training augmentation), each prediction is turned back, the 8 probabilities are averaged and stored
as logit(mean p) in <run>/logits_<split>_tta.npz. The ensemble over seeds is done later, from these files.

The test split is only exported when asked for (--splits val test): keep it for the final evaluation.

    python export_logits.py runs_noblur/early_all_tl_lr3e-04_s?            # validation only
    python export_logits.py runs_noblur/early_all_tl_lr3e-04_s? --tta      # validation, with TTA
    python export_logits.py runs_noblur/early_all_tl_lr3e-04_s? --splits val test
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json

import numpy as np

import config
import utils
import data_utils
import tensorflow.keras as keras


EPS = 1e-7
DIHEDRAL = [(k, flip) for k in range(4) for flip in (False, True)]   # the 8 flips / 90 degree rotations


def _transform(a, k, flip):
    """Rotate a batch (B, H, W, ...) by k * 90 degrees, then flip left-right."""
    a = np.rot90(a, k, axes=(1, 2))
    return np.ascontiguousarray(a[:, :, ::-1] if flip else a)


def _untransform(a, k, flip):
    """Undo _transform on a batch of predictions (B, H, W)."""
    a = a[:, :, ::-1] if flip else a
    return np.ascontiguousarray(np.rot90(a, -k, axes=(1, 2)))


def predict_logits(predict, x, tta=False):
    """Logits (B, H, W) for x (array, or list of arrays for two-input models); with tta: logit of the mean
    probability over the 8 flips / rotations."""
    if not tta:
        return predict(x)
    p = np.zeros(predict(x).shape, np.float64)
    for k, flip in DIHEDRAL:
        xt = [_transform(a, k, flip) for a in x] if isinstance(x, list) else _transform(x, k, flip)
        p += _untransform(1.0 / (1.0 + np.exp(-predict(xt).astype(np.float64))), k, flip)
    p = np.clip(p / len(DIHEDRAL), EPS, 1 - EPS)
    return (np.log(p) - np.log1p(-p)).astype(np.float32)


def export(run_dir, splits, data_dir, batch_size=8, overwrite=False, tta=False):
    r = json.load(open(os.path.join(run_dir, "result.json")))
    weights = os.path.join(run_dir, "best.weights.h5")
    model = None
    for split in splits:
        out = os.path.join(run_dir, f"logits_{split}{'_tta' if tta else ''}.npz")
        if os.path.exists(out) and not overwrite:
            print(f"[SKIP] {out} exists")
            continue
        ds = data_utils.ChipDataset(split, r["fusion"], r["channels"], None, data_dir)
        if model is None:
            sizes = ds.input_sizes
            N, M = (sizes[0], None) if r["fusion"] == "early" else (sizes[1], sizes[0])
            full = utils.load_model(r["fusion"], N, M, model_path=weights, transfer_learning=False,
                                    input_channels=ds.inputs, strategy=r.get("strategy"),
                                    attention=r.get("attention"), backbone=r.get("backbone", "resnet50"))
            model = keras.Model(full.inputs, full.get_layer("final_conv").output)
            predict = lambda x: np.asarray(model(x, training=False))[..., 0].astype(np.float32)

        logits, masks = [], []
        for start in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
            if r["fusion"] == "early":
                x = np.stack([x for x, _ in items])
            else:
                x = [np.stack([x[k] for x, _ in items]) for k in range(len(ds.inputs))]
            logits.append(predict_logits(predict, x, tta))
            masks.append(np.stack([m for _, m in items])[..., 0])
        logits, masks = np.concatenate(logits), np.concatenate(masks).astype(np.uint8)

        pred, true = logits > 0, masks == 1
        iou = (pred & true).sum() / max((pred | true).sum(), 1)
        check = f"   (training, without TTA: best_val_iou {r['best_val_iou']:.4f})" if split == "val" else ""
        print(f"[OK] {run_dir} {split}{' TTA' if tta else ''}: {len(ds)} chips, IoU at p > 0.5 = {iou:.4f}{check}")
        np.savez_compressed(out, logits=logits.astype(np.float16), mask=masks, names=np.array(ds.ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run folders, e.g. runs_noblur/early_all_tl_lr3e-04_s?")
    parser.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                        help="default: val only; add test only for the final evaluation")
    parser.add_argument("--data", default=config.DATA_DIR, help="folder with the repaired patches (data_fixed)")
    parser.add_argument("--overwrite", action="store_true", help="export again even if the file exists")
    parser.add_argument("--tta", action="store_true", help="test-time augmentation: mean over the 8 flips / rotations")
    args = parser.parse_args()
    for run in args.runs:
        export(run.rstrip("/"), args.splits, args.data, overwrite=args.overwrite, tta=args.tta)
        keras.backend.clear_session()
