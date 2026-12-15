#!/bin/bash
# Transfer learning vs scratch, a fair comparison (8 new runs). Early fusion, all 15 channels, lr 3e-4 for both.
#
# Why: in run_experiments.sh the seed-0 runs were also used to choose the learning rate (best of three), so they are
# biased upward and are left out here. Seeds 1 and 2 already exist from run_experiments.sh; this trains seeds 3-6 for
# both settings and compares seeds 1-6 (6 vs 6) with an exact two-sided permutation test on the difference of means.
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation, from the RTS-detection folder:
#     bash run_tl_seeds.sh 2>&1 | tee runs/tl_seeds_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs
train() { python train.py --fusion early --data "$DATA" --skip-existing "$@"; }

echo "=== transfer learning vs scratch (all channels, lr 3e-4, seeds 3-6) ==="
for seed in 3 4 5 6; do
  train --channels all --tl 0 --lr 3e-4 --seed $seed
  train --channels all --tl 1 --lr 3e-4 --seed $seed
done

python - <<'EOF'
import itertools, json
import numpy as np
seeds = range(1, 7)
iou = {tl: np.array([json.load(open(f"runs/early_all_{tl}_lr3e-04_s{s}/result.json"))["best_val_iou"] for s in seeds])
       for tl in ("scratch", "tl")}

print("\ntransfer learning vs scratch (all channels, lr 3e-4, seeds 1-6): best validation IoU")
for tl, v in iou.items():
    print(f"  {tl:8s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
diff = iou["tl"].mean() - iou["scratch"].mean()

# exact permutation test: every way of splitting the 12 runs into two groups of 6
both = np.concatenate([iou["tl"], iou["scratch"]])
diffs = np.array([both[list(g)].mean() - np.delete(both, list(g)).mean() for g in itertools.combinations(range(12), 6)])
p = np.mean(np.abs(diffs) >= abs(diff) - 1e-12)
print(f"\n  difference (tl - scratch): {diff:+.4f}   permutation test p = {p:.3f}"
      f"   ({'significant' if p < 0.05 else 'not significant'} at 0.05)")
EOF
