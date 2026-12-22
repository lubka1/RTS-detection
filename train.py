import os
# Hide TensorFlow's C++ start-up messages (e.g. "Unable to register cuDNN factory"); must be set before TensorFlow is
# imported (config / utils import it). Python errors are still shown. Run with TF_CPP_MIN_LOG_LEVEL=0 to see everything.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import config
import utils
import data_utils
import losses

import json
import time
import random
import argparse
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
tf.debugging.set_log_device_placement(True)
import tensorflow.keras as keras
import segmentation_models as sm
import wandb
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint

print("[INFO] TensorFlow version:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"[INFO] GPU(s) detected: {[gpu.name for gpu in gpus]}")
else:
    print("[INFO] No GPU detected. Training will use CPU.")

BACKBONE = config.BACKBONE
batch_size = config.BATCH_SIZE
LR = config.LR
EPOCHS = config.EPOCHS
patienceRLR = config.patienceRLR
patienceES = config.patienceES
factor = config.factor

STRATEGY = config.STRATEGY
ATTENTION = config.ATTENTION


def train_model(fusion_type, batch_size, channels="all", transfer_learning=config.TL, seed=config.SEED, lr=LR,
                skip_existing=False, runs_dir="runs", strategy=STRATEGY, attention=ATTENTION, loss="focal_dice",
                backbone=BACKBONE, init_from=None, bootstrap=False):

    """
    Train the fusion model based on selected configuration.

    Args:
        fusion_type (str): Fusion type - one of ['early', 'middle', 'late'].
        batch_size (int): Batch size.
        channels: preset ('all', 's2', 'no_last5') or list of channel names (see data_utils.py).
        transfer_learning (bool): ImageNet weights for the encoder (custom_models/pretrained.py).
        seed (int): random seed of this run.
        lr (float): initial learning rate (Adam).
        skip_existing (bool): do nothing if this run already has a result.json.
        runs_dir (str): folder for the results, one sub-folder per run.
        strategy (str): middle / late fusion: 'concat', 'average' or 'gated' (default config.STRATEGY).
        attention (bool): middle / late fusion: CBAM after the fusion (default config.ATTENTION).
        loss (str): training loss, see losses.py ('focal_dice' default; others are added to the run name).
        backbone (str): encoder, 'resnet50' (default config.BACKBONE), 'resnet34' or 'resnet18' (early fusion;
            added to the run name).
        init_from (str): run folder whose best.weights.h5 is the starting point (fine-tuning); the run must have the
            same fusion, channels and backbone. '_from_<its loss>' is added to the run name.
        bootstrap (bool): bagging - train on a bootstrap resample of the training chips, drawn with the run's seed
            (data_utils.get_data); '_bag' is added to the run name.

    Returns:
        float: Best validation IoU score.
    Saves <runs_dir>/<run name>/best.weights.h5 and <runs_dir>/<run name>/result.json.
    """
    chans = data_utils.resolve_channels(channels)
    run_name = (f"{fusion_type}_{data_utils.channels_name(chans)}_{'tl' if transfer_learning else 'scratch'}"
                f"_lr{lr:.0e}_s{seed}")
    if fusion_type in ("middle", "late"):
        run_name += f"_{strategy}{'_att' if attention else ''}"
    if loss != "focal_dice":
        run_name += f"_{loss}"
    if backbone != BACKBONE:
        run_name += f"_{backbone}"
    if init_from:
        with open(os.path.join(init_from, 'result.json')) as fh:
            source = json.load(fh)
        for key, value in (("fusion", fusion_type), ("channels", chans), ("backbone", backbone)):
            if source.get(key, BACKBONE if key == "backbone" else None) != value:
                raise ValueError(f"--init-from {init_from}: {key} is {source.get(key)!r}, this run uses {value!r}")
        run_name += f"_from_{source.get('loss', 'focal_dice')}"
    if bootstrap:
        run_name += "_bag"
    run_dir = os.path.join(runs_dir, run_name)
    augmentation = [type(t).__name__ for t in utils.train_transform]
    if skip_existing and os.path.exists(os.path.join(run_dir, 'result.json')):
        with open(os.path.join(run_dir, 'result.json')) as fh:
            best = json.load(fh)["best_val_iou"]
        print(f"[SKIP] {run_name} already done (best val IoU {best:.4f})")
        return best
    os.makedirs(run_dir, exist_ok=True)

    print(f"\nStarting training: {run_name}")
    print(f"[DEBUG] Strategy: {strategy}, Attention: {attention}, Transfer Learning: {transfer_learning}, "
          f"LR: {lr}, Seed: {seed}")

    # Initialize wandb
    wandb.init(
        project="fusion-unet",
        name=run_name,
        group=os.path.basename(os.path.normpath(runs_dir)),
        config={
            "fusion_type": fusion_type,
            "channels": chans,
            "epochs": EPOCHS,
            "batch_size": batch_size,
            "learning_rate": lr,
            "backbone": backbone,
            "strategy": strategy,
            "attention": attention,
            "transfer_learning": transfer_learning,
            "seed": seed,
            "data": config.DATA_DIR,
            "augmentation": augmentation,
            "loss": loss,
            "init_from": init_from,
            "bootstrap": bool(bootstrap),
        },
        sync_tensorboard=False,
        #settings=wandb.Settings(_disable_stats=True)  # Asynchronous upload and no summary stats (system metrics like CPU/GPU usage, memory usage)
    )

    train_dataloader, val_dataloader, N, M = data_utils.get_data(fusion_type, batch_size, chans,
                                                                 bootstrap_seed=seed if bootstrap else None)

    init_weights = os.path.join(init_from, 'best.weights.h5') if init_from else None
    if init_weights:
        print(f"[INFO] starting from the weights of {init_from} (best val IoU {source['best_val_iou']:.4f})")
    model = utils.load_model(fusion_type, N, M, model_path=init_weights, transfer_learning=transfer_learning,
                             input_channels=train_dataloader.dataset.inputs, strategy=strategy, attention=attention,
                             backbone=backbone)

    model.compile(
        keras.optimizers.Adam(lr),
        losses.get_loss(loss),
        metrics = [
            keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5),
            utils.f_score
        ],
        # XLA on the GPU cannot compile the gradient of the per-image loop (tf.map_fn) in the Lovasz hinge,
        # so the Lovasz losses train without XLA; all other losses keep the Keras default ("auto")
        jit_compile=False if loss.startswith("lovasz") else "auto"
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(os.path.join(run_dir, 'best.weights.h5'), save_weights_only=True, save_best_only=True, monitor='val_binary_io_u', mode='max'),
        #keras.callbacks.ModelCheckpoint('best_f1.weights.h5', monitor='val_f_score', save_best_only=True, save_weights_only=True, mode='max'),
        keras.callbacks.ReduceLROnPlateau(monitor='val_binary_io_u', mode='max', factor=factor, patience=patienceRLR, verbose=1, min_lr=config.min_lr),
        keras.callbacks.EarlyStopping(monitor='val_binary_io_u', patience=patienceES, mode='max'),
        WandbMetricsLogger(),
        ]

    # Train
    start_time = time.time()
    print('Started training')
    history = model.fit(
        train_dataloader,
        epochs=EPOCHS,
        callbacks=callbacks,
        validation_data=val_dataloader,
        #workers=0,
        #use_multiprocessing=False,
    )
    elapsed_time = time.time() - start_time
    print('Training complete. Elapsed time: '+str(elapsed_time))

    val_iou = history.history['val_binary_io_u']
    best_val_iou = float(max(val_iou))

    with open(os.path.join(run_dir, 'result.json'), 'w') as fh:
        json.dump({
            "run": run_name, "fusion": fusion_type, "channels_name": data_utils.channels_name(chans), "channels": chans,
            "tl": bool(transfer_learning), "lr": lr, "seed": seed, "strategy": strategy, "attention": bool(attention),
            "data": config.DATA_DIR, "augmentation": augmentation, "loss": loss, "backbone": backbone,
            "init_from": init_from, "bootstrap": bool(bootstrap), "params": int(model.count_params()), "best_val_iou": best_val_iou, "best_epoch": int(np.argmax(val_iou)) + 1,
            "epochs_run": len(val_iou), "minutes": round(elapsed_time / 60, 1),
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
            "finished": datetime.now().isoformat(timespec="seconds"),
        }, fh, indent=2)

    wandb.log({"final_val_iou": best_val_iou})
    wandb.finish()

    #utils.plot_history(history)

    keras.backend.clear_session()

    return best_val_iou

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", type=str, required=True, choices=["early", "middle", "late"], help="Select fusion mode")
    parser.add_argument("--channels", nargs="+", default=["all"],
                        help="preset (all, s2, no_last5, s2_s1, s2_dem) or channel names, e.g. --channels B02 B03 B04 NDVI slope_deg")
    parser.add_argument("--tl", type=int, choices=[0, 1], default=int(config.TL), help="1 = ImageNet transfer learning")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--lr", type=float, default=config.LR, help="initial learning rate")
    parser.add_argument("--data", default=config.DATA_DIR, help="folder with the repaired patches (data_fixed)")
    parser.add_argument("--skip-existing", action="store_true", help="skip if <runs-dir>/<run>/result.json exists")
    parser.add_argument("--runs-dir", default="runs", help="folder for the results, one sub-folder per run")
    parser.add_argument("--strategy", choices=["concat", "average", "gated"], default=config.STRATEGY,
                        help="middle / late fusion: how the two streams are fused")
    parser.add_argument("--attention", type=int, choices=[0, 1], default=int(config.ATTENTION),
                        help="middle / late fusion: 1 = CBAM attention after the fusion")
    parser.add_argument("--loss", choices=losses.LOSSES, default="focal_dice", help="training loss (losses.py)")
    parser.add_argument("--backbone", choices=["resnet50", "resnet34", "resnet18"], default=config.BACKBONE,
                        help="encoder (resnet34 / resnet18 only for early fusion)")
    parser.add_argument("--init-from", default=None,
                        help="run folder whose best.weights.h5 is the starting point (fine-tuning), e.g. "
                             "runs_noblur/early_all_tl_lr3e-04_s1_bce")
    parser.add_argument("--bootstrap", action="store_true",
                        help="bagging: train on a bootstrap resample of the training chips (drawn with --seed)")

    args = parser.parse_args()
    config.DATA_DIR = args.data
    np.random.seed(args.seed)
    random.seed(args.seed)
    tf.random.set_seed(args.seed)

    best_iou = train_model(args.fusion, batch_size, args.channels, bool(args.tl), args.seed, args.lr,
                           args.skip_existing, args.runs_dir, args.strategy, bool(args.attention), args.loss,
                           args.backbone, args.init_from, args.bootstrap)

    print(f"[RESULT] Best Validation IoU for fusion type '{args.fusion}': {best_iou:.4f}")

