#!/bin/bash
# Smaller encoder: early fusion with ResNet-18 instead of ResNet-50 (UNet++, all 15 channels, no blur, lr 3e-4,
# seeds 1-6, 6 runs), transfer learning or from scratch as in run_early_noblur.sh (ImageNet ResNet-18 weights from
# qubvel/classification_models, first layer adapted as for ResNet-50, see custom_models/pretrained.py).
# The whole model has 34.4 M parameters with ResNet-50 and 17.0 M with ResNet-18 (634 training chips); a smaller
# model may overfit less. (ResNet-34, 27.1 M, is also available: --backbone resnet34.)
# Compared with the early-fusion baseline (run_early_noblur.sh, ResNet-50), 6 vs 6 seeds, exact two-sided
# permutation test.
# Trains on the data with the per-scene Sentinel-2 offset (data_utils.s2_offsets); the baseline trained before it.
# Results: runs_noblur/<run>/result.json (with the parameter count) and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation:
#     bash run_resnet18.sh 2>&1 | tee -a runs_noblur/resnet18_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi
if ! grep -q "s2_offsets" data_utils.py; then echo "data_utils.py has no Sentinel-2 offset fix - run git pull first"; exit 1; fi

analyse() {
python - "$@" <<'EOF'
import itertools, json, os, sys
import numpy as np
SEEDS = (1, 2, 3, 4, 5, 6)

def results(tl, suffix=""):
    files = [f"runs_noblur/early_all_{tl}_lr3e-04_s{s}{suffix}/result.json" for s in SEEDS]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit("missing results:\n  " + "\n  ".join(missing))
    return [json.load(open(f)) for f in files]

def perm_p(a, b):
    """exact two-sided permutation test: every way of splitting the runs into two groups of len(a)"""
    both, d = np.concatenate([a, b]), abs(a.mean() - b.mean())
    diffs = [abs(both[list(g)].mean() - np.delete(both, list(g)).mean())
             for g in itertools.combinations(range(len(both)), len(a))]
    return np.mean(np.array(diffs) >= d - 1e-12)

iou = lambda rs: np.array([r["best_val_iou"] for r in rs])
early = {tl: iou(results(tl)) for tl in ("scratch", "tl")}       # from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(int(tl == "tl"))
    sys.exit()

small = results(tl, "_resnet18")
r = {"early ResNet-50": early[tl], "early ResNet-18": iou(small)}
print(f"\n=== smaller encoder, without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
print(f"ResNet-18 model: {small[0]['params'] / 1e6:.1f} M parameters")
print("best validation IoU, mean +- sd")
for k, v in r.items():
    print(f"  {k:16s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
a, b = "early ResNet-18", "early ResNet-50"
p = perm_p(r[a], r[b])
print("\ncomparison (difference of the means, exact permutation test 6 vs 6)")
print(f"  {a} vs {b}   {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}{'   significant at 0.05' if p < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"

echo "=== early fusion, ResNet-18 encoder (seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  python train.py --fusion early --backbone resnet18 --channels all --data "$DATA" --runs-dir runs_noblur \
                  --skip-existing --lr 3e-4 --tl $TL --seed $seed
done

analyse summary
