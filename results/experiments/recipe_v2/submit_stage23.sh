#!/bin/bash
# Directive F Stages 2 and 3 on Tiger (SiT NFE 4 cost runs go to Ionic). From the worktree root, after committing.
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/recipe_v2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall dependency command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 ${3:+--dependency=afterok:$3} -J rv_$1 \
    --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4")
  echo "$1 $j $sha stage23" | tee -a $E/jobs.txt
}
S2="--space S2_full_history"
for cell in "edm2 4 03:25:00" "edm2 6 03:45:00" "sit 6 02:25:00"; do set -- $cell
  for a in "mmd_s2_fixedendpoint:--fixed-endpoint" "latentmse_s2_freeendpoint:--objective mse" "latentmse_s2_fixedendpoint:--objective mse --fixed-endpoint"; do for s in 123 124 125; do
    x=${1}_${2}steps_${a%%:*}_seed$s; c=$E/controls/$x.json
    job $x $3 "" "[ -f $c ] || $PY scripts/train.py --model $1 --nfe $2 --seed $s $S2 ${a#*:} --recipe-v2 --out $c; $PY scripts/evaluate.py --model $1 --control $c --out $E/scores/${x}_50k.json; \
$PY results/experiments/hparam_tuning/heldout.py --model $1 --control $c --out $E/heldout"
  done; done
done
job bank5k_sit_cfg2 01:15:00 "" "$PY results/experiments/recipe_v2/make_bank5k_sit_cfg2.py"; bank=$j
for n in 4 6; do for s in 123 124 125; do
  x=sitcfg2p0_${n}steps_mmd_s2_freeendpoint_seed$s; c=$E/controls/$x.json
  job $x $([ $n = 4 ] && echo 02:20:00 || echo 03:00:00) $bank "[ -f $c ] || $PY scripts/train.py --model sit_cfg2.0 --nfe $n --seed $s $S2 --recipe-v2 --out $c; \
$PY scripts/evaluate.py --model sit_cfg2.0 --control $c --guidance 2.0 --out $E/scores/${x}_at2.0_50k.json; $PY scripts/evaluate.py --model sit_cfg2.0 --control $c --guidance 1.375 --out $E/scores/${x}_at1.375_50k.json"
  y=sit_${n}steps_mmd_s2_freeendpoint_seed$s
  job ${y}_at2.0 00:35:00 "" "$PY scripts/evaluate.py --model sit --control $E/controls/$y.json --guidance 2.0 --out $E/scores/${y}_at2.0_50k.json"
done; done
