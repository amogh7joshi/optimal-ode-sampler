#!/bin/bash
# usage: bash consolidated/regularity_fnet/scripts/submit.sh ; from the repo root. Writes jobs.txt.
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
D=consolidated/regularity_fnet
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
: > $D/jobs.txt
ALL=""
sub() { # name wall cmd
  name=$1; tl=$2; shift 2
  id=$(sbatch --parsable -A fheide --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$tl --gres=gpu:1 --mem=64G --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --exclude=tiger-g06c1g4 --wrap="$ENVS && $*") || exit 1
  echo "$name $id $tl" >> $D/jobs.txt; ALL="$ALL:$id"
}
for m in cifar10 ffhq; do sub fn_smooth_$m 00:35:00 $PY -I -u $D/scripts/fnet_smooth.py --model $m --chunk-s 128; done
for m in cifar ffhq; do for p in 0 1; do sub fn_rank_${m}_$p 00:40:00 $PY -I -u $D/scripts/fnet_rank.py --model $m --part $p --nparts 2; done; done
id=$(sbatch --parsable -A fheide --job-name=fn_report --output=$D/logs/fn_report.log --error=$D/logs/fn_report.log --time=01:05:00 --partition=cpu --mem=4G --dependency=afterany$ALL --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $PY -I $D/scripts/fnet_report.py")
echo "fn_report $id 01:05:00 afterany" >> $D/jobs.txt
cat $D/jobs.txt
