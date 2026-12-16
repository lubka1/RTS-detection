#!/bin/bash
# Loss comparison on the final model (PR project, RQ4): early fusion WITHOUT blur augmentation, all 15 channels,
# UNet++ / ResNet-50, lr 3e-4, seeds 1-6, transfer learning or from scratch as in run_early_noblur.sh (higher mean).
# 18 runs:  bce (binary cross-entropy), lovasz (Lovasz hinge), lovasz_bce (Lovasz hinge + cross-entropy)  - losses.py
# The focal + Dice baseline comes from run_early_noblur.sh (same seeds). Each loss is compared with it, 6 vs 6 seeds,
# exact two-sided permutation test, Holm-adjusted over the 3 comparisons.
# Results: runs_noblur/<run>_<loss>/result.json and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation (after run_early_noblur.sh):
#     bash run_losses.sh 2>&1 | tee -a runs_noblur/losses_log.txt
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

def iou(tl, suffix=""):
    files = [f"runs_noblur/early_all_{tl}_lr3e-04_s{s}{suffix}/result.json" for s in SEEDS]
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

early = {tl: iou(tl) for tl in ("scratch", "tl")}               # focal + Dice, from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(int(tl == "tl"))
    sys.exit()

r = {"focal + Dice": early[tl], "BCE": iou(tl, "_bce"), "Lovasz hinge": iou(tl, "_lovasz"),
     "Lovasz hinge + BCE": iou(tl, "_lovasz_bce")}
print(f"\n=== losses, early fusion without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
print("best validation IoU (p > 0.5), mean +- sd")
for k, v in r.items():
    print(f"  {k:20s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
pairs = [(k, "focal + Dice") for k in ("BCE", "Lovasz hinge", "Lovasz hinge + BCE")]
ps = np.array([perm_p(r[a], r[b]) for a, b in pairs])
print("\ncomparisons (difference of the means, exact permutation test 6 vs 6, Holm-adjusted over these 3)")
for (a, b), p, ph in zip(pairs, ps, holm(ps)):
    print(f"  {a:20s} vs {b:12s} {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}   Holm p = {ph:.3f}"
          f"{'   significant at 0.05' if ph < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"

echo "=== losses: bce, lovasz, lovasz_bce (early fusion, all channels, seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  for loss in bce lovasz lovasz_bce; do
    python train.py --fusion early --channels all --loss $loss --data "$DATA" --runs-dir runs_noblur --skip-existing \
                    --lr 3e-4 --tl $TL --seed $seed
  done
done

analyse summary
