#!/bin/bash
# Early-fusion experiments (UNet++ / ResNet-50), all in one go. Results: runs/<run>/result.json and wandb (fusion-unet).
#
# Stage 1 - learning rate (6 runs): all 15 channels, seed 0, lr 1e-4 / 3e-4 / 1e-3, from scratch and with ImageNet
#           transfer learning (TL). The best lr on validation is chosen separately for scratch and for TL.
# Stage 2 - transfer learning (4 new runs): all 15 channels, scratch vs TL at their chosen lr, seeds 0 1 2
#           (seed 0 is already done in stage 1). The setting with the higher mean validation IoU wins.
# Stage 3 - channels (6 runs): with the winning TL setting and its lr, seeds 0 1 2:
#   s2        Sentinel-2 + NDVI only (11 channels)                - baseline without fusion
#   no_last5  all without B05 B06 B07 VH rel_elev_m (10 channels)  - the 5 channels ranked last by Fisher
#   (all = 15 channels comes from stage 2)
# Region split, normalisation and channels: data_utils.py; transfer learning: custom_models/pretrained.py.
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation, from the RTS-detection folder, DATA = the folder with the repaired patches:
#     DATA=/path/to/data_fixed bash run_experiments.sh 2>&1 | tee experiments_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs
train() { python train.py --fusion early --data "$DATA" --skip-existing "$@"; }

echo "=== stage 1: learning rate (all channels, seed 0) ==="
for tl in 0 1; do
  for lr in 1e-4 3e-4 1e-3; do
    train --channels all --tl $tl --lr $lr --seed 0
  done
done

python - <<'EOF' > runs/chosen_lr.txt
import glob, json
best = {}
for f in glob.glob("runs/early_all_*_s0/result.json"):
    r = json.load(open(f))
    if r["tl"] not in best or r["best_val_iou"] > best[r["tl"]]["best_val_iou"]:
        best[r["tl"]] = r
print(f'{best[False]["lr"]:g} {best[True]["lr"]:g}')
EOF
read LR_SCRATCH LR_TL < runs/chosen_lr.txt
echo "chosen learning rate: scratch $LR_SCRATCH, transfer learning $LR_TL"

echo "=== stage 2: transfer learning (all channels, 3 seeds) ==="
for seed in 0 1 2; do
  train --channels all --tl 0 --lr $LR_SCRATCH --seed $seed
  train --channels all --tl 1 --lr $LR_TL --seed $seed
done

LR_SCRATCH=$LR_SCRATCH LR_TL=$LR_TL python - <<'EOF' > runs/chosen_tl.txt
import glob, json, os
import numpy as np
lr = {0: float(os.environ["LR_SCRATCH"]), 1: float(os.environ["LR_TL"])}
mean = {}
for tl in (0, 1):
    v = [json.load(open(f))["best_val_iou"] for f in glob.glob(f"runs/early_all_{'tl' if tl else 'scratch'}_*/result.json")
         if abs(json.load(open(f))["lr"] - lr[tl]) < 1e-12]
    mean[tl] = np.mean(v)
win = 1 if mean[1] > mean[0] else 0
print(win, f"{lr[win]:g}")
EOF
read TL_WIN LR_WIN < runs/chosen_tl.txt
echo "transfer learning wins: $([ $TL_WIN = 1 ] && echo yes || echo no) (lr $LR_WIN)"

echo "=== stage 3: channels (winning TL setting, 3 seeds) ==="
for seed in 0 1 2; do
  for ch in s2 no_last5; do
    train --channels $ch --tl $TL_WIN --lr $LR_WIN --seed $seed
  done
done

LR_SCRATCH=$LR_SCRATCH LR_TL=$LR_TL TL_WIN=$TL_WIN python - <<'EOF'
import collections, glob, json, os
import numpy as np
runs = [json.load(open(f)) for f in sorted(glob.glob("runs/early_*/result.json"))]
lr = {False: float(os.environ["LR_SCRATCH"]), True: float(os.environ["LR_TL"])}
win = os.environ["TL_WIN"] == "1"
name = lambda tl: "tl" if tl else "scratch"
show = lambda v: f"{np.mean(v):.4f} +- {np.std(v):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}"

print("\nstage 1 (all channels, seed 0): best validation IoU")
for r in sorted((r for r in runs if r["channels_name"] == "all" and r["seed"] == 0), key=lambda r: (r["tl"], r["lr"])):
    print(f"  {name(r['tl']):8s} lr {r['lr']:g}   {r['best_val_iou']:.4f}   (best epoch {r['best_epoch']})")

res = collections.defaultdict(list)
for r in runs:
    if abs(r["lr"] - lr[r["tl"]]) < 1e-12:
        res[(r["channels_name"], r["tl"])].append(r["best_val_iou"])
print("\nstage 2 (all channels): best validation IoU, mean +- sd over seeds")
for tl in (False, True):
    print(f"  {name(tl):8s} lr {lr[tl]:g}   {show(res[('all', tl)])}")
print(f"\nstage 3 (with {name(win)}, lr {lr[win]:g}): best validation IoU, mean +- sd over seeds")
for ch in ("s2", "all", "no_last5"):
    print(f"  {ch:9s} {show(res[(ch, win)])}")
EOF
