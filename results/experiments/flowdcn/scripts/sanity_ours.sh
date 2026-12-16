#!/bin/bash
# usage: bash flowdcn/scripts/sanity_ours.sh <refs dep ids a:b:c> ; sbatch --wait sanity job (<=10 min)
F=flowdcn
S=sit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$S/scripts:$S/bench/scripts:$S/protocol_audit/scripts"
sbatch --wait --parsable --dependency=afterok:$1 --job-name=fdcn_ours_sanity --output=$F/logs/fdcn_ours_sanity.log --error=$F/logs/fdcn_ours_sanity.log --time=00:10:00 -A fheide \
  --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
  --wrap="$ENVS && $PY -u $F/scripts/sanity_ours.py && $PY -u $F/scripts/design_fdcn.py --name sanity_mmd_xi_N5 --n 5 --objective mmd --xi --budget-s 150 --val-every 10"
