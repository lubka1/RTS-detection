#!/bin/bash
# Gated residual fusion (fusion.GatedResidualFusion) in middle fusion WITHOUT blur augmentation. UNet++ / ResNet-50,
# all 15 channels, lr 3e-4, seeds 1-6 (6 runs), transfer learning or from scratch as in run_early_noblur.sh.
# At each of the four fused skip levels:  fused = S2 + gate * proj(S1 + DEM),  gate = sigmoid(conv1x1([S2, S1 + DEM]));
# proj starts at zero, so the model starts as Sentinel-2 alone and adds Sentinel-1 + DEM where training finds it useful.
# Compared with middle fusion concat (run_fusion.sh) and early fusion (run_early_noblur.sh), 6 vs 6 seeds, exact
# two-sided permutation test, Holm-adjusted over the 2 comparisons.
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation (after run_fusion.sh):
#     bash run_gated.sh 2>&1 | tee -a runs_noblur/gated_log.txt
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

early = {tl: iou("early", tl) for tl in ("scratch", "tl")}       # from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(int(tl == "tl"))
    sys.exit()

r = {"early": early[tl], "middle concat": iou("middle", tl, "_concat"), "middle gated": iou("middle", tl, "_gated")}
print(f"\n=== gated residual fusion, without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
print("best validation IoU, mean +- sd")
for k, v in r.items():
    print(f"  {k:14s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
pairs = [("middle gated", "middle concat"), ("middle gated", "early")]
ps = np.array([perm_p(r[a], r[b]) for a, b in pairs])
adj = np.minimum(1.0, np.maximum.accumulate(np.sort(ps) * np.arange(len(ps), 0, -1)))[np.argsort(np.argsort(ps))]
print("\ncomparisons (difference of the means, exact permutation test 6 vs 6, Holm-adjusted over these 2)")
for (a, b), p, ph in zip(pairs, ps, adj):
    print(f"  {a:14s} vs {b:14s} {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}   Holm p = {ph:.3f}"
          f"{'   significant at 0.05' if ph < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"
n_concat=$(ls runs_noblur/middle_all_*_s?_concat/result.json 2>/dev/null | wc -l)
if [ "$n_concat" -lt 6 ]; then echo "middle concat results from run_fusion.sh are missing - run run_fusion.sh first"; exit 1; fi

echo "=== middle fusion, gated residual (seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  python train.py --fusion middle --strategy gated --attention 0 --channels all --data "$DATA" --runs-dir runs_noblur \
                  --skip-existing --lr 3e-4 --tl $TL --seed $seed
done

analyse summary
