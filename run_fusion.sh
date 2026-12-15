#!/bin/bash
# Fusion comparison WITHOUT blur augmentation (flips + 90 degree rotations only). UNet++ / ResNet-50, all 15 channels,
# lr 3e-4, seeds 1-6. Transfer learning or from scratch: whichever has the higher mean in run_early_noblur.sh.
# Middle / late fusion inputs: Sentinel-1 + DEM (4 channels) and Sentinel-2 + NDVI (11 channels).
#
# Stage 1 - fusion type (12 runs): middle and late fusion, both concat without attention.
#           Early fusion (the baseline) comes from run_early_noblur.sh.
# Stage 2 - ablations on the stage-1 winner (12 runs): whichever of middle / late fusion has the higher mean is run
#           with weighted average instead of concat, and with concat + CBAM attention after the fusion; each is
#           compared with that fusion's concat without attention. Skipped if early fusion beats both (strategy and
#           attention do not exist in early fusion).
# Every comparison is 6 vs 6 seeds with an exact two-sided permutation test.
# Results: runs_noblur/<run>/result.json and wandb (project fusion-unet, group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# Start it after run_early_noblur.sh has finished (it needs those results). On the GPU workstation:
#     bash run_fusion.sh 2>&1 | tee -a runs_noblur/fusion_log.txt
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
mode = sys.argv[1]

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

def table(title, r, pairs):
    print(f"\n{title}: best validation IoU, mean +- sd")
    for k, v in r.items():
        print(f"  {k:26s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
    for a, b in pairs:
        p = perm_p(r[a], r[b])
        print(f"  {a:26s} vs {b:20s} {r[a].mean() - r[b].mean():+.4f}   permutation test p = {p:.3f}"
              f"{'   significant at 0.05' if p < 0.05 else ''}")

early = {tl: iou("early", tl) for tl in ("scratch", "tl")}       # from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if mode == "tl":
    print(int(tl == "tl"))
    sys.exit()

s1 = {"early": early[tl], "middle concat": iou("middle", tl, "_concat"), "late concat": iou("late", tl, "_concat")}
best = max(("middle", "late"), key=lambda f: s1[f"{f} concat"].mean())
if s1["early"].mean() >= s1[f"{best} concat"].mean():
    best = None
if mode == "fusion":
    print(best or "none")
    sys.exit()

print(f"\n=== results without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
table("stage 1 - fusion type (concat, no attention)", s1,
      [("middle concat", "early"), ("late concat", "early"), ("middle concat", "late concat")])
if best is None:
    print("\nstage 2 skipped: early fusion has the highest mean")
else:
    s2 = {f"{best} concat": s1[f"{best} concat"], f"{best} average": iou(best, tl, "_average"),
          f"{best} concat + attention": iou(best, tl, "_concat_att")}
    table(f"stage 2 - ablations on {best} fusion", s2,
          [(f"{best} average", f"{best} concat"), (f"{best} concat + attention", f"{best} concat")])
EOF
}

TL=$(analyse tl)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"
train() { python train.py --data "$DATA" --runs-dir runs_noblur --skip-existing --channels all --lr 3e-4 --tl $TL "$@"; }

echo "=== stage 1: fusion type (concat, no attention, seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  train --fusion middle --strategy concat --attention 0 --seed $seed
  train --fusion late --strategy concat --attention 0 --seed $seed
done

FUSION=$(analyse fusion)
if [ "$FUSION" = none ]; then
  echo "early fusion has the highest mean - stage 2 (strategy / attention) is skipped"
else
  echo "=== stage 2: ablations on $FUSION fusion (seeds 1-6) ==="
  for seed in 1 2 3 4 5 6; do
    train --fusion $FUSION --strategy average --attention 0 --seed $seed
    train --fusion $FUSION --strategy concat --attention 1 --seed $seed
  done
fi

analyse summary
