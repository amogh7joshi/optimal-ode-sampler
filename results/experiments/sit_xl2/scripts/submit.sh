#!/bin/bash
# usage: bash submit.sh ; submits all jobs from the repo root
S=sit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$S/logs/$name.log --error=$S/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $S/scripts/$*"
}
A1=$(sub sit_refs "" refs.py)
A2=$(sub sit_design afterok:$A1 design_eval.py)
ALL=$A2
for k in 0 1 2 3; do j=$(sub sit_refshard$k "" fid_job.py --ref-shard $k); ALL=$ALL:$j; done
for n in 5 10 20; do
  for s in euler ab2; do j=$(sub sit_fid_${s}_$n "" fid_job.py --sampler $s --n $n); ALL=$ALL:$j; done
  j=$(sub sit_fid_optimal_$n afterok:$A2 fid_job.py --sampler optimal --n $n); ALL=$ALL:$j
done
F=$(sub sit_assemble afterany:$ALL assemble.py)
echo "refs=$A1 design=$A2 assemble=$F all=$ALL"
