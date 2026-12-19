#!/bin/bash
# Stage 2 of Directive O: S2 with structured weights on one basis, SiT NFE 4 and 6, MMD, 1,500 steps x batch 32, seeds 123-125, from S2's
# standard start (recipe of converged_reruns: method T2). Each: train -> full 50k score (FID, IS, precision / recall, CLIP) -> held-out MMD.
# The matched S2 solvers are rescored by the same scorer (their stored scores predate the CLIP metrics). usage: submit_trial.sh BASIS
set -e
b=$1; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/structured_operators; sha=$(git rev-parse --short HEAD)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/logs $E/controls $E/scores $E/heldout
job() {  # name wall command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 -J ot_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3")
  echo "$1 $j $sha" | tee -a $E/jobs.txt
}
for n in 4 6; do
  [ $n = 4 ] && w=01:50:00 || w=02:20:00
  for s in 123 124 125; do
    x=sit_${n}steps_mmd_${b}_seed$s; c=$E/controls/$x.json
    job $x $w "[ -f $c ] || $PY scripts/train.py --model sit --nfe $n --seed $s --structured-weights $b --out $c; \
$PY scripts/evaluate.py --model sit --control $c --out $E/scores/${x}_50k.json; \
OC_FAST=0 $PY results/experiments/latent_conventions/heldout.py --model sit --control $c --out $E/heldout/$x.json"
  done
  evals=""
  for s in 123 124 125; do
    x=sit_${n}steps_mmd_s2_freeendpoint_seed$s
    evals="$evals $PY scripts/evaluate.py --model sit --control $M/results/experiments/converged_reruns/controls/$x.json --out $E/scores/${x}_50k.json;"
  done
  job sit_${n}steps_mmd_s2_rescored 01:50:00 "$evals"
done
