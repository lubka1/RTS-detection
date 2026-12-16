#!/bin/bash
# Middle-fusion variants WITHOUT blur augmentation (flips + 90 degree rotations only). UNet++ / ResNet-50, all 15
# channels, lr 3e-4, seeds 1-6, transfer learning or from scratch as in run_early_noblur.sh (higher mean).
# 12 runs:
#   middle average             weighted average of the two streams instead of concat (one learned weight per level)
#   middle concat + attention  concat, then CBAM attention on the fused features
# Compared with middle concat (no attention) and early fusion from run_fusion.sh / run_early_noblur.sh.
# Every comparison is 6 vs 6 seeds with an exact two-sided permutation test; Holm-adjusted p-values are printed too
# (several comparisons are made on the same runs).
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation (after run_fusion.sh):
#     bash run_middle_ablations.sh 2>&1 | tee -a runs_noblur/middle_ablations_log.txt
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

def iou(fusion, tl, suffix=""):
    files = [f"runs_noblur/{fusion}_all_{tl}_lr3e-04_s{s}{suffix}/result.json" for s in SEEDS]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit("missing results:\n  " + "\n  ".join(missing))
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

early = {tl: iou("early", tl) for tl in ("scratch", "tl")}       # from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(int(tl == "tl"))
    sys.exit()

r = {"early": early[tl], "middle concat": iou("middle", tl, "_concat"),
     "middle average": iou("middle", tl, "_average"), "middle concat + attention": iou("middle", tl, "_concat_att")}
print(f"\n=== middle-fusion variants without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
print("best validation IoU, mean +- sd")
for k, v in r.items():
    print(f"  {k:26s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
pairs = [("middle average", "middle concat"), ("middle concat + attention", "middle concat"),
         ("middle average", "early"), ("middle concat + attention", "early")]
ps = np.array([perm_p(r[a], r[b]) for a, b in pairs])
print("\ncomparisons (difference of the means, exact permutation test 6 vs 6, Holm-adjusted over these 4)")
for (a, b), p, ph in zip(pairs, ps, holm(ps)):
    print(f"  {a:26s} vs {b:14s} {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}   Holm p = {ph:.3f}"
          f"{'   significant at 0.05' if ph < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"
n_concat=$(ls runs_noblur/middle_all_*_s?_concat/result.json 2>/dev/null | wc -l)
if [ "$n_concat" -lt 6 ]; then echo "middle concat results from run_fusion.sh are missing - run run_fusion.sh first"; exit 1; fi

echo "=== middle-fusion variants (seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  for v in "average 0" "concat 1"; do
    set -- $v
    python train.py --fusion middle --strategy $1 --attention $2 --data "$DATA" --runs-dir runs_noblur --skip-existing \
                    --channels all --lr 3e-4 --tl $TL --seed $seed
  done
done

analyse summary
