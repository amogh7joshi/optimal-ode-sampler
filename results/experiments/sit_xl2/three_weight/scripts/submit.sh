#!/bin/bash
# usage: bash sit_xl2/three_weight/scripts/submit.sh ; from the repo root
O=sit_xl2/three_weight
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$O/logs/$name.log --error=$O/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $O/scripts/run.py $*"
}
A=$(sub tw_fid5 "" --mode fidelity --n 5)
B=$(sub tw_fid10 "" --mode fidelity --n 10)
C=$(sub tw_lam10_5 afterok:$A --mode distribution --n 5 --lam 10 --budget-s 900)
echo "$A,$B,$C"
