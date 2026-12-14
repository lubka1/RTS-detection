"""SSTA onboard model: small DPU-friendly U-Net, trained on the GPU server (TF 2.18 / Keras 3).

Model: MobileNetV2 encoder (alpha 0.35, ImageNet; RGB filters on B04/B03/B02, zero-init on the other
channels) + U-Net decoder of DPU operations only (Conv, BN, ReLU, nearest UpSampling, Concatenate).
Activations: plain ReLU everywhere. MobileNetV2's ReLU6 is replaced before training, because the Vitis AI 3.0
compiler rejects ReLU6 for the EVK1000 DPU (XCOM_ACGEN_NONLINEAR_TYPE_ERROR at block_1_expand); swapping it only
at quantisation time changed the network and cost most of the INT8 accuracy. Trained with ReLU = runs with ReLU.
Output: one logit per pixel (sigmoid + threshold run on the ARM after the DPU).
Training: full 256 x 256 chips (no slump-centred crops, so the model sees the true slump prior),
flips / 90-degree rotations, focal + Dice. Model selection: validation IoU at the best validation threshold.

    python ssta_train.py --data arrays --out runs/relu_s0
Outputs: weights.npz (portable: rebuilt in TF 2.10 / Keras 2 on the laptop for Vitis AI), best.weights.h5,
         history.csv, summary.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
import numpy as np
import tensorflow as tf
from keras import layers

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--limit", type=int, default=0, help="quick test with N chips per split")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
keras.utils.set_random_seed(args.seed)
TAUS = np.linspace(0.05, 0.95, 19)


def load(split):
    d = np.load(os.path.join(args.data, f"data_{split}.npz"))
    X, y = d["X"], d["y"]
    if args.limit:
        X, y = X[:args.limit], y[:args.limit]
    return np.clip(X, -8, 8).astype(np.float32), y


Xtr, ytr = load("train")
Xva, yva = load("val")
CHANNELS = json.load(open(os.path.join(args.data, "norm_stats.json")))["channels"]
NCH = Xtr.shape[-1]
print("train", Xtr.shape, "val", Xva.shape, "channels", CHANNELS, flush=True)


class Chips(keras.utils.PyDataset):
    def __init__(self, X, y, **kw):
        super().__init__(**kw)
        self.X, self.y = X, y
        self.idx = np.random.permutation(len(X))

    def __len__(self):
        return max(len(self.X) // args.batch, 1)

    def on_epoch_end(self):
        self.idx = np.random.permutation(len(self.X))

    def __getitem__(self, i):
        b = self.idx[i * args.batch:(i + 1) * args.batch]
        x, y = self.X[b].copy(), self.y[b].astype(np.float32)
        for j in range(len(b)):
            k = np.random.randint(4)
            x[j], y[j] = np.rot90(x[j], k), np.rot90(y[j], k)
            if np.random.rand() < 0.5:
                x[j], y[j] = x[j][:, ::-1], y[j][:, ::-1]
        return x, y


def conv_bn_relu(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build_model(input_shape, alpha=0.35):
    """Identical layer order to SSTA/project/step2_train.py (Keras 2), so weights.npz loads there."""
    base = keras.applications.MobileNetV2(input_shape=input_shape, alpha=alpha, include_top=False, weights=None)
    for layer in base.layers:                       # ReLU6 -> ReLU (the DPU compiler rejects ReLU6, see top)
        if isinstance(layer, layers.ReLU):
            layer.max_value = None
    names =["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu",
             "block_13_expand_relu", "block_16_project"]
    skips = [base.get_layer(n).output for n in names]
    x = skips[-1]
    for skip, f in zip(reversed(skips[:-1]), [96, 64, 48, 32]):
        x = layers.UpSampling2D(2, interpolation="nearest")(x)
        x = layers.Concatenate()([x, skip])
        x = conv_bn_relu(x, f)
        x = conv_bn_relu(x, f)
    x = layers.UpSampling2D(2, interpolation="nearest")(x)
    x = conv_bn_relu(x, 16)
    return keras.Model(base.input, layers.Conv2D(1, 1, name="logits")(x), name="rts_mnv2_unet")


def imagenet_init(model, alpha=0.35):
    ref = keras.applications.MobileNetV2(input_shape=(224, 224, 3), alpha=alpha, include_top=False,
                                         weights="imagenet")
    ours = {l.name for l in model.layers}
    n = 0
    for layer in ref.layers:
        w = layer.get_weights()
        if not w or layer.name not in ours:
            continue
        if layer.name == "Conv1":
            # RGB filters unchanged on B04/B03/B02; all other channels start at zero
            k = w[0]
            new = np.zeros(k.shape[:2] + (NCH, k.shape[3]), k.dtype)
            for band, rgb in (("B04", 0), ("B03", 1), ("B02", 2)):
                if band in CHANNELS:
                    new[:, :, CHANNELS.index(band)] = k[:, :, rgb]
            w = [new]
        model.get_layer(layer.name).set_weights(w)
        n += 1
    print(f"ImageNet weights copied into {n} encoder layers", flush=True)


def focal_dice(y, z, alpha=0.8, gamma=3.0):
    y = tf.cast(y, tf.float32)
    z = tf.cast(z, tf.float32)
    p = tf.sigmoid(z)
    ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z)
    pt = y * p + (1 - y) * (1 - p)
    a = y * alpha + (1 - y) * (1 - alpha)
    focal = tf.reduce_mean(a * (1 - pt) ** gamma * ce)
    inter = tf.reduce_sum(p * y, [1, 2, 3])
    dice = 1 - tf.reduce_mean((2 * inter + 1) / (tf.reduce_sum(p + y, [1, 2, 3]) + 1))
    return focal + dice


def iou(z, y, thr):
    p, t = z > thr, y > 0
    return float((p & t).sum() / max((p | t).sum(), 1))


def best_iou(z, y):
    v = [iou(z, y, np.log(t / (1 - t))) for t in TAUS]
    return max(v), float(TAUS[int(np.argmax(v))])


class Select(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best, self.wait, self.t0, self.rows = -1.0, 0, time.time(), []

    def on_epoch_end(self, epoch, logs=None):
        v, tau = best_iou(self.model.predict(Xva, batch_size=args.batch, verbose=0), yva)
        m = (time.time() - self.t0) / 60
        self.rows.append((epoch + 1, float(logs["loss"]), v, tau, m))
        print(f"epoch {epoch + 1:3d}  loss {logs['loss']:.4f}  val IoU {v:.4f} (tau {tau:.2f})  {m:.1f} min",
              flush=True)
        if v > self.best:
            self.best, self.wait = v, 0
            self.model.save_weights(os.path.join(args.out, "best.weights.h5"))
            np.savez(os.path.join(args.out, "weights.npz"), *self.model.get_weights())
        else:
            self.wait += 1
            if self.wait >= args.patience:
                self.model.stop_training = True


model = build_model((256, 256, NCH))
imagenet_init(model)
print(f"parameters: {model.count_params():,}", flush=True)
model.compile(optimizer=keras.optimizers.Adam(args.lr), loss=focal_dice)
sel = Select()
model.fit(Chips(Xtr, ytr), epochs=args.epochs, verbose=2, callbacks=[sel,
          keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1)])
with open(os.path.join(args.out, "history.csv"), "w") as fh:
    fh.write("epoch,loss,val_iou_best_tau,tau,minutes\n")
    fh.writelines(f"{e},{l:.5f},{v:.5f},{t:.2f},{m:.2f}\n" for e, l, v, t, m in sel.rows)
json.dump({"channels": CHANNELS, "parameters": int(model.count_params()), "best_val_iou": sel.best,
           "epochs_run": len(sel.rows), "seed": args.seed, "activation": "relu"},
          open(os.path.join(args.out, "summary.json"), "w"), indent=2)
print("done: best validation IoU", round(sel.best, 4), "-> bring back", os.path.join(args.out, "weights.npz"))
