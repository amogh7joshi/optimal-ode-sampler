#!/bin/bash
# usage: bash submit.sh ; from the repo root
S=sit_xl2
D=$S/distribution
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $D/scripts/$*"
}
ALL=""
for lam in 1 10; do
  d=$(sub dist_design_l$lam "" design_arm.py --lam $lam)
  e=$(sub dist_eval_l$lam afterok:$d eval_arm.py --lam $lam)
  echo "lam$lam design=$d eval=$e"
  ALL="$ALL${ALL:+:}$e"
done
echo "assemble=$(sub dist_assemble afterok:$ALL assemble.py)"
