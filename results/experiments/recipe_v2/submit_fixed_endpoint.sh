#!/bin/bash
# S2 trained with the conventional endpoint fixed (MMD, recipe_v2) at NFE 3 and 5, SiT and EDM2, then the endpoint gradient there (recompute_v2 item 1).
# usage: submit_fixed_endpoint.sh <job ids to wait for, colon separated>   (from the worktree root, after committing)
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/recipe_v2; G=$M/results/experiments/recompute_v2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall dependency folder command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 --dependency=$3 -J rv_$1 --output=$4/logs/$1.log --error=$4/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $5")
  echo "$1 $j $sha" | tee -a $4/jobs.txt
}
wait=$1
for cell in "sit 3 01:35:00 01:30:00" "sit 5 02:10:00 01:30:00" "edm2 3 03:25:00 02:30:00" "edm2 5 03:25:00 02:30:00"; do set -- $cell $wait; ids=
  for s in 123 124 125; do x=${1}_${2}steps_mmd_s2_fixedendpoint_seed$s; c=$E/controls/$x.json
    job $x $3 afterany:$5 $E "[ -f $c ] || $PY scripts/train.py --model $1 --nfe $2 --seed $s --space S2_full_history --fixed-endpoint --recipe-v2 --out $c; \
$PY scripts/evaluate.py --model $1 --control $c --out $E/scores/${x}_50k.json; $PY results/experiments/hparam_tuning/heldout.py --model $1 --control $c --out $E/heldout"
    ids=$ids:$j
  done
  job endpoint_${1}_${2}_with_trained_fixed $4 afterok$ids $G "$PY results/experiments/recompute_v2/endpoint_gradient.py --model $1 --nfe $2"
done
