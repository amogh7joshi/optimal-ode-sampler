#!/bin/bash
# usage: bash flowdcn/scripts/submit_learned_smoke.sh ; from the repo root. One <=10 min smoke each for DSS and BezierFlow (waited on).
F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
run() {
  name=$1; shift
  sbatch --wait --parsable --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=00:10:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts && $PY -u $*"
}
run fdcn_smoke_dss $F/scripts/dss_search.py --n 5 --budget-s 60 --eq-n 32 --name smoke_dss &
run fdcn_smoke_bez $F/scripts/bez_train.py --ns 4 --rounds 1 --eq-n 32 --tag smoke_bez --gen-n 100 --control False &
wait
