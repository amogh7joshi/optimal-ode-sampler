#!/bin/bash
# BezierFlow 50k ADM evals on FlowDCN (the fix script's ev call with an empty dependency was refused by sbatch, so these were never submitted).
F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts"
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
for n in 3 4 5 6 8 10; do for s in 0 1 2 3 4; do name=fdcn_bez_fdcn_N${n}_$s
  echo -n "$(sbatch --parsable --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=${TL[$n]} -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $PY -u $F/scripts/gen_arm_fdcn.py --arm ctl_bez_fdcn_N$n --shard $s --adm") "
done; done; echo
