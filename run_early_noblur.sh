#!/bin/bash
# Early fusion WITHOUT blur augmentation (flips + 90 degree rotations only) - the baseline for the fusion comparison.
# All 15 channels, lr 3e-4 (chosen in run_experiments.sh), seeds 1-6 (6 runs). Transfer learning or from scratch:
# whichever has the higher mean validation IoU in run_tl_seeds.sh (with blur, seeds 1-6).
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur); the results with blur
# stay in runs/. At the end the same 6 seeds with and without blur are compared (exact permutation test, 6 vs 6).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# Start it only after run_tl_seeds.sh has finished (it needs those results). On the GPU workstation:
#     git pull
#     mkdir -p runs_noblur && bash run_early_noblur.sh 2>&1 | tee runs_noblur/log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi

compare() {
python - "$@" <<'EOF'
import itertools, json, os, sys
import numpy as np
SEEDS = (1, 2, 3, 4, 5, 6)

def iou(folder, tl):
    files = [f"{folder}/early_all_{tl}_lr3e-04_s{s}/result.json" for s in SEEDS]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit("missing results (has run_tl_seeds.sh finished?):\n  " + "\n  ".join(missing))
    return np.array([json.load(open(f))["best_val_iou"] for f in files])

def perm_p(a, b):
    """exact two-sided permutation test: every way of splitting the runs into two groups of len(a)"""
    both, d = np.concatenate([a, b]), abs(a.mean() - b.mean())
    diffs = [abs(both[list(g)].mean() - np.delete(both, list(g)).mean())
             for g in itertools.combinations(range(len(both)), len(a))]
    return np.mean(np.array(diffs) >= d - 1e-12)

def show(v):
    return f"{v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}"

blur = {tl: iou("runs", tl) for tl in ("scratch", "tl")}
win = "tl" if blur["tl"].mean() > blur["scratch"].mean() else "scratch"
if sys.argv[1] == "winner":
    print(int(win == "tl"))
    sys.exit()

print("\nwith blur (runs/, all channels, lr 3e-4, seeds 1-6): best validation IoU, mean +- sd")
for tl in ("scratch", "tl"):
    print(f"  {tl:8s} {show(blur[tl])}")
print(f"  difference (tl - scratch): {blur['tl'].mean() - blur['scratch'].mean():+.4f}   "
      f"permutation test p = {perm_p(blur['tl'], blur['scratch']):.3f}   -> {win} used")

nb = iou("runs_noblur", win)
print(f"\n{win}, all channels, lr 3e-4, seeds 1-6: with vs without blur")
print(f"  with blur     {show(blur[win])}")
print(f"  without blur  {show(nb)}")
print(f"  difference (without - with): {nb.mean() - blur[win].mean():+.4f}   "
      f"permutation test p = {perm_p(nb, blur[win]):.3f}")
EOF
}

TL_WIN=$(compare winner)
echo "used: $([ $TL_WIN = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_tl_seeds.sh)"
echo "=== early fusion without blur (all channels, lr 3e-4, seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  python train.py --fusion early --data "$DATA" --runs-dir runs_noblur --skip-existing \
                  --channels all --tl $TL_WIN --lr 3e-4 --seed $seed
done

compare summary
