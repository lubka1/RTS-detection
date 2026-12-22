#!/bin/bash
# Bagging (Breiman 1996; PR lecture Ch. 4-2): early fusion, all 15 channels, no blur, lr 3e-4, ResNet-50, 6 runs
# (seeds 1-6), each trained on its own bootstrap resample of the 634 training chips (as many chips, drawn with
# replacement with the run's seed: train.py --bootstrap, data_utils.get_data). Transfer learning or from scratch as in
# run_early_noblur.sh.
# The seed ensemble of the PR project (run_early_noblur.sh, seeds 1-6) varies only the random seed and trains every
# model on the same chips; bagging also varies the training chips. The scores of the 6 bagged models are exported
# (validation and test, with and without TTA) so the PR analysis can compare the bagged ensemble with the seed
# ensemble on test.
# Trains on the data with the per-scene Sentinel-2 offset (data_utils.s2_offsets); the seed-ensemble models trained
# before it (12 of the 634 training chips differ).
# Results: runs_noblur/<run>_bag/result.json, logits_{val,test}{,_tta}.npz, and wandb (project fusion-unet).
# Runs that already have a result.json, and exports that already exist, are skipped, so the script can simply be
# started again after a crash.
#
# On the GPU workstation:
#     bash run_bagging.sh 2>&1 | tee -a runs_noblur/bagging_log.txt
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data_fixed}
mkdir -p runs_noblur
if grep -q "A.Blur" utils.py; then echo "utils.py still has the blur augmentation - run git pull first"; exit 1; fi
if ! grep -q "s2_offsets" data_utils.py; then echo "data_utils.py has no Sentinel-2 offset fix - run git pull first"; exit 1; fi
if ! grep -q "bootstrap_seed" data_utils.py; then echo "data_utils.py has no bootstrap option - run git pull first"; exit 1; fi

analyse() {
python - "$@" <<'PY'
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

bag = results(tl, "_bag")
r = {"early, same chips (seeds)": early[tl], "early, bootstrap (bagging)": iou(bag)}
print(f"\n=== bagging, without blur ({tl}, all channels, lr 3e-4, seeds 1-6) ===")
print("best validation IoU of the single models, mean +- sd")
for k, v in r.items():
    print(f"  {k:27s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds: {', '.join(f'{x:.4f}' for x in v)}")
a, b = "early, bootstrap (bagging)", "early, same chips (seeds)"
p = perm_p(r[a], r[b])
print("\ncomparison of the single models (difference of the means, exact permutation test 6 vs 6)")
print(f"  bootstrap vs same chips   {r[a].mean() - r[b].mean():+.4f}   p = {p:.3f}{'   significant at 0.05' if p < 0.05 else ''}")
print("\nthe ensembles (bagged vs seed ensemble) are compared on test in the PR analysis, from the exported scores")
PY
}

TL=$(analyse tl)
TLNAME=$([ $TL = 1 ] && echo tl || echo scratch)
echo "used: $([ $TL = 1 ] && echo 'transfer learning' || echo 'from scratch') (higher mean in run_early_noblur.sh)"

echo "=== bagging: early fusion, bootstrap resample of the training chips (seeds 1-6) ==="
for seed in 1 2 3 4 5 6; do
  python train.py --fusion early --channels all --data "$DATA" --runs-dir runs_noblur \
                  --skip-existing --lr 3e-4 --tl $TL --seed $seed --bootstrap
done

echo "=== exporting the scores of the bagged models (validation and test, with and without TTA) ==="
RUNS=$(ls -d runs_noblur/early_all_${TLNAME}_lr3e-04_s?_bag)
python export_logits.py $RUNS --splits val test --data "$DATA"
python export_logits.py $RUNS --splits val test --data "$DATA" --tta

analyse summary
