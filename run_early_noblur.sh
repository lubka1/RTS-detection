#!/bin/bash
# Early fusion WITHOUT blur augmentation (flips + 90 degree rotations only): transfer learning vs from scratch, and
# the early-fusion baseline for the fusion comparison. All 15 channels, lr 3e-4 (chosen in run_experiments.sh),
# seeds 1-6 for both settings (12 runs). At the end: TL vs scratch, 6 vs 6, exact two-sided permutation test.
# The setting with the higher mean validation IoU is the early-fusion baseline.
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur); the results with blur
# (run_experiments.sh) stay in runs/.
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation, from the RTS-detection folder:
#     mkdir -p runs_noblur && bash run_early_noblur.sh 2>&1 | tee -a runs_noblur/log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi

echo "=== early fusion without blur: scratch vs transfer learning (all channels, lr 3e-4, seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  for tl in 0 1; do
    python train.py --fusion early --data "$DATA" --runs-dir runs_noblur --skip-existing \
                    --channels all --tl $tl --lr 3e-4 --seed $seed
  done
done

python - <<'EOF'
import itertools, json
import numpy as np
SEEDS = (1, 2, 3, 4, 5, 6)
iou = {tl: np.array([json.load(open(f"runs_noblur/early_all_{tl}_lr3e-04_s{s}/result.json"))["best_val_iou"]
                     for s in SEEDS]) for tl in ("scratch", "tl")}

def perm_p(a, b):
    """exact two-sided permutation test: every way of splitting the runs into two groups of len(a)"""
    both, d = np.concatenate([a, b]), abs(a.mean() - b.mean())
    diffs = [abs(both[list(g)].mean() - np.delete(both, list(g)).mean())
             for g in itertools.combinations(range(len(both)), len(a))]
    return np.mean(np.array(diffs) >= d - 1e-12)

print("\nearly fusion without blur (all channels, lr 3e-4, seeds 1-6): best validation IoU, mean +- sd")
for tl, v in iou.items():
    print(f"  {tl:8s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
diff = iou["tl"].mean() - iou["scratch"].mean()
p = perm_p(iou["tl"], iou["scratch"])
print(f"  difference (tl - scratch): {diff:+.4f}   permutation test p = {p:.3f}   "
      f"({'significant' if p < 0.05 else 'not significant'} at 0.05)")
print(f"  early-fusion baseline: {'tl' if diff > 0 else 'scratch'} (higher mean)")
EOF
