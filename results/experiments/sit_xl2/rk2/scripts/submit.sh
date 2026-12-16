#!/bin/bash
# usage: bash sit_xl2/rk2/scripts/submit.sh ; from the repo root
O=sit_xl2/rk2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; shift
  sbatch --parsable --job-name=$name --output=$O/logs/$name.log --error=$O/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $O/scripts/run.py $*"
}
echo "$(sub rk2_heun --mode heun),$(sub rk2_opt --mode optimal)"
