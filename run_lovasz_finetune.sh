#!/bin/bash
# Lovasz hinge as fine-tuning (PR project, RQ4): early fusion WITHOUT blur augmentation, all 15 channels,
# UNet++ / ResNet-50, seeds 1-6, 6 runs. Each run starts from the best weights of the BCE run with the same seed
# (run_losses.sh) and continues with the Lovasz hinge (losses.py) at lr 1e-4.
# Why: trained from the start (run_losses.sh, lr 3e-4) the Lovasz hinge collapsed to a constant output (logit ~ 0
# everywhere, val IoU ~0.05). The authors' README (github.com/bermanmaxim/LovaszSoftmax) says "you might have best
# results by optimizing with cross-entropy first and finetuning with our loss" and that the best learning rate "might
# be different from the best ones for cross-entropy"; lr 1e-4 (the lowest value of the learning-rate test) was fixed
# before any fine-tuning result was seen. Same epochs, early stopping and lr reduction as all other runs.
# Compared with (exact two-sided tests, Holm-adjusted over the 2):
#   * its BCE starting point, paired by seed (sign-flip test over the 64 sign patterns of the 6 differences)
#   * focal + Dice (run_early_noblur.sh), 6 vs 6 seeds (permutation test)
# The Lovasz losses train without XLA (train.py). Trains on the data with the per-scene Sentinel-2 offset.
# Results: runs_noblur/early_all_tl_lr1e-04_s<seed>_lovasz_from_bce/result.json and wandb (group runs_noblur).
# Runs that already have a result.json are skipped, so the script can simply be started again after a crash.
#
# On the GPU workstation (after run_losses.sh):
#     bash run_lovasz_finetune.sh 2>&1 | tee -a runs_noblur/lovasz_finetune_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi
if ! grep -q "s2_offsets" data_utils.py; then echo "data_utils.py has no Sentinel-2 offset fix - run git pull first"; exit 1; fi
if ! grep -q -- "--init-from" train.py; then echo "train.py has no --init-from option - run git pull first"; exit 1; fi

analyse() {
python - "$@" <<'EOF'
import itertools, json, os, sys
import numpy as np
SEEDS = (1, 2, 3, 4, 5, 6)

def iou(tl, middle, suffix=""):
    files = [f"runs_noblur/early_all_{tl}_{middle}_s{s}{suffix}/result.json" for s in SEEDS]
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

def signflip_p(a, b):
    """exact two-sided paired test: every sign pattern of the differences a - b"""
    d = a - b
    stats = [abs((d * s).mean()) for s in itertools.product((1, -1), repeat=len(d))]
    return np.mean(np.array(stats) >= abs(d.mean()) - 1e-12)

def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj

early = {tl: iou(tl, "lr3e-04") for tl in ("scratch", "tl")}          # focal + Dice, from run_early_noblur.sh
tl = "tl" if early["tl"].mean() > early["scratch"].mean() else "scratch"
if sys.argv[1] == "tl":
    print(tl)
    sys.exit()
if sys.argv[1] == "check":                                            # the BCE starting points must exist
    iou(tl, "lr3e-04", "_bce")
    sys.exit()

r = {"focal + Dice": early[tl], "BCE (start)": iou(tl, "lr3e-04", "_bce"),
     "Lovasz fine-tuned": iou(tl, "lr1e-04", "_lovasz_from_bce")}
print(f"\n=== Lovasz hinge fine-tuned from BCE, early fusion without blur ({tl}, all channels, seeds 1-6) ===")
print("best validation IoU (p > 0.5), mean +- sd")
for k, v in r.items():
    print(f"  {k:18s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
d = r["Lovasz fine-tuned"] - r["BCE (start)"]
print(f"  change from the BCE start per seed: {', '.join(f'{x:+.4f}' for x in d)}")
ps = np.array([signflip_p(r["Lovasz fine-tuned"], r["BCE (start)"]), perm_p(r["Lovasz fine-tuned"], r["focal + Dice"])])
print("\ncomparisons (difference of the means, exact tests, Holm-adjusted over these 2)")
for (a, b, test), p, ph in zip([("Lovasz fine-tuned", "BCE (start)", "paired sign-flip"),
                                ("Lovasz fine-tuned", "focal + Dice", "permutation 6 vs 6")], ps, holm(ps)):
    print(f"  {a} vs {b:12s} {r[a].mean() - r[b].mean():+.4f}   {test:18s} p = {p:.3f}   Holm p = {ph:.3f}"
          f"{'   significant at 0.05' if ph < 0.05 else ''}")
EOF
}

TL=$(analyse tl)
analyse check
echo "used: $([ $TL = tl ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"

echo "=== Lovasz hinge fine-tuned from the BCE runs, lr 1e-4 (seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  python train.py --fusion early --channels all --loss lovasz --data "$DATA" --runs-dir runs_noblur --skip-existing \
                  --lr 1e-4 --tl $([ $TL = tl ] && echo 1 || echo 0) --seed $seed \
                  --init-from runs_noblur/early_all_${TL}_lr3e-04_s${seed}_bce
done

analyse summary
