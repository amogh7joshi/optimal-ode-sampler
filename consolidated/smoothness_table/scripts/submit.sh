#!/bin/bash
# usage: bash consolidated/smoothness_table/scripts/submit.sh ; from the repo root. Writes jobs.txt.
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
D=consolidated/smoothness_table
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
: > $D/jobs.txt
ALL=""
sub() { # model wall chunk-s
  m=$1; tl=$2; cs=$3
  id=$(sbatch --parsable -A fheide --nice=0 --job-name=smt_$m --output=$D/logs/smt_$m.log --error=$D/logs/smt_$m.log --time=$tl --gres=gpu:1 --mem=64G --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --exclude=tiger-g06c1g4 --wrap="$ENVS && $PY -I -u $D/scripts/smoothness.py --model $m --chunk-s $cs") || exit 1
  echo "smt_$m $id $tl" >> $D/jobs.txt; ALL="$ALL:$id"
}
sub edm2 01:00:00 16
sub sit 01:00:00 32
sub flowdcn 01:00:00 32
sub cifar10 00:50:00 128
sub ffhq 00:50:00 64
sub afhqv2 00:50:00 64
id=$(sbatch --parsable -A fheide --nice=0 --job-name=smt_report --output=$D/logs/smt_report.log --error=$D/logs/smt_report.log --time=01:05:00 --partition=cpu --mem=4G --dependency=afterany$ALL --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $PY -I $D/scripts/report.py")
echo "smt_report $id 01:05:00 afterany" >> $D/jobs.txt
cat $D/jobs.txt
