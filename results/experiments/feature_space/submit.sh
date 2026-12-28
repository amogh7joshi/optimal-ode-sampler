#!/bin/bash
# Directive R part A: arm 3 (fixed analytic first step + first weight sum free, recipe_v2) trained with the MMD on CLIP features or raw latents. From the worktree root, after committing.
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/feature_space; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/controls $E/scores $E/heldout $E/logs $E/tracker
job() {  # name wall dependency command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 $3 -J fs_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4")
  echo "$1 $j $sha" | tee -a $E/jobs.txt
}
job banks 01:05:00 "" "$PY results/experiments/feature_space/make_banks.py"; banks=$j
for n in 4 6; do for f in clip latent; do for s in 123 124 125; do
  [ $n = 4 ] && w=02:05:00 || w=02:45:00
  x=sit_${n}steps_mmd-${f}_fixedafs_firstsum_seed$s; c=$E/controls/$x.json
  job $x $w --dependency=afterok:$banks "[ -f $c ] || $PY scripts/train.py --model sit --nfe $n --seed $s --fixed-first-step sum_free --features $f --recipe-v2 --out $c; \
$PY scripts/evaluate.py --model sit --control $c --out $E/scores/${x}_50k.json; $PY results/experiments/hparam_tuning/heldout.py --model sit --control $c --out $E/heldout"
done; done; done
