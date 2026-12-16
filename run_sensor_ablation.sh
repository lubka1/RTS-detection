#!/bin/bash
# Sensor ablation on the final model: early fusion WITHOUT blur augmentation (flips + 90 degree rotations only),
# UNet++ / ResNet-50, lr 3e-4, seeds 1-6, transfer learning or from scratch as in run_early_noblur.sh (higher mean).
# 18 runs:
#   s2       Sentinel-2 + NDVI (11 channels)                    - no fusion
#   s2_s1    Sentinel-2 + NDVI + Sentinel-1 VV VH (13 channels)  - without DEM
#   s2_dem   Sentinel-2 + NDVI + DEM slope, rel. elev. (13)      - without Sentinel-1
#   all (15 channels, S2 + S1 + DEM) comes from run_early_noblur.sh.
# Every comparison is 6 vs 6 seeds with an exact two-sided permutation test; Holm-adjusted p-values are printed too
# (several comparisons are made on the same runs).
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation (after run_early_noblur.sh):
#     bash run_sensor_ablation.sh 2>&1 | tee -a runs_noblur/sensor_ablation_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi

analyse() {
python - "$@" <<'EOF'
import itertools, json, os, sys
import numpy as np
SEEDS = (1, 2, 3, 4, 5, 6)

def iou(channels, tl):
    files = [f"runs_noblur/early_{channels}_{tl}_lr3e-04_s{s}/result.json" for s in SEEDS]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit("missing results (has run_early_noblur.sh finished?):\n  " + "\n  ".join(missing))
    return np.array([json.load(open(f))["best_val_iou"] for f in files])

def perm_p(a, b):
    """exact two-sided permutation test: every way of splitting the runs into two groups of len(a)"""
    both, d = np.concatenate([a, b]), abs(a.mean() - b.mean())
    diffs = [abs(both[list(g)].mean() - np.delete(both, list(g)).mean())
             for g in itertools.combinations(range(len(both)), len(a))]
    return np.mean(np.array(diffs) >= d - 1e-12)

def holm(ps):
    """Holm-Bonferroni adjusted p-values, in the original order"""
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj

early = {tl: iou("all", tl) for tl in ("scratch", "tl")}        # from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(int(tl == "tl"))
    sys.exit()

r = {"S2": iou("s2", tl), "S2 + S1": iou("s2_s1", tl), "S2 + DEM": iou("s2_dem", tl), "S2 + S1 + DEM (all)": early[tl]}
print(f"\n=== sensor ablation, early fusion without blur ({tl}, lr 3e-4, seeds 1-6) ===")
print("best validation IoU, mean +- sd")
for k, v in r.items():
    print(f"  {k:20s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
pairs = [("S2 + S1 + DEM (all)", "S2"), ("S2 + S1", "S2"), ("S2 + DEM", "S2"),
         ("S2 + S1 + DEM (all)", "S2 + S1"), ("S2 + S1 + DEM (all)", "S2 + DEM")]
ps = np.array([perm_p(r[a], r[b]) for a, b in pairs])
print("\ncomparisons (difference of the means, exact permutation test 6 vs 6, Holm-adjusted over these 5)")
for (a, b), p, ph in zip(pairs, ps, holm(ps)):
    print(f"  {a:20s} vs {b:9s} {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}   Holm p = {ph:.3f}"
          f"{'   significant at 0.05' if ph < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"

echo "=== sensor ablation: s2, s2_s1, s2_dem (early fusion, seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  for ch in s2 s2_s1 s2_dem; do
    python train.py --fusion early --channels $ch --data "$DATA" --runs-dir runs_noblur --skip-existing \
                    --lr 3e-4 --tl $TL --seed $seed
  done
done

analyse summary
