#!/bin/bash
# Directives I and N. usage: [NICE=n] submit.sh prices | train "4 6" ["learned rows fixed fixedsum full"] ["sit edm2 flowdcn"]     (from the worktree root, after committing)
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/query_placement; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall command
  j=$(sbatch --parsable -A fheide --nice=${NICE:-0} --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 -J qp_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3")
  echo "$1 $j $sha" | tee -a $E/jobs.txt
}
case $1 in
prices) for m in sit edm2; do for n in 3 4 5 6; do job price_${m}_$n 01:00:00 "$PY results/experiments/query_placement/price.py --model $m --nfe $n"; done; done;;
train)
  for m in ${4:-sit edm2}; do for n in $2; do for a in ${3:-learned rows}; do for s in 123 124 125; do
    case $a in learned) arm=queryplacement; f="--query-place learned";; rows) arm=freerowsums; f="--relax consistency";;
      fixed) arm=fixedafs; f="--fixed-first-step sum_fixed";; fixedsum) arm=fixedafs_firstsum; f="--fixed-first-step sum_free";; full) arm=fullfirststep; f="--query-place learned --free-rows";; esac
    case $m$n in sit3) w=01:35:00;; sit4) w=01:50:00;; sit5) w=02:10:00;; sit6) w=02:25:00;; edm2[345]) w=03:25:00;; edm26) w=03:45:00;; flowdcn3) w=02:45:00;; flowdcn4) w=03:20:00;; flowdcn5) w=04:00:00;; flowdcn6) w=04:40:00;; esac
    x=${m}_${n}steps_mmd_${arm}_seed$s; c=$E/controls/$x.json
    job $x $w "[ -f $c ] || $PY scripts/train.py --model $m --nfe $n --seed $s $f --recipe-v2 --out $c; $PY scripts/evaluate.py --model $m --control $c --out $E/scores/${x}_50k.json; \
$PY results/experiments/hparam_tuning/heldout.py --model $m --control $c --out $E/heldout"
  done; done; done; done;;
esac
