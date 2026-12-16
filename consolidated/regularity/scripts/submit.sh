#!/bin/bash
# usage: bash consolidated/regularity/scripts/submit.sh ; from the repo root. Writes jobs.txt.
D=consolidated/regularity
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
: > $D/jobs.txt
ALL=""
sub() { # name wall cmd
  name=$1; tl=$2; shift 2
  id=$(sbatch --parsable -A fheide --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$tl --gres=gpu:1 --mem=64G --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --exclude=tiger-g06c1g4 --wrap="$ENVS && $*") || exit 1
  echo "$name $id $tl" >> $D/jobs.txt; ALL="$ALL:$id"
}
for ctl in classical mmd; do
  for m in sit flowdcn; do sub reg_${m}_$ctl 00:40:00 $PY -I -u $D/scripts/regularity.py --model $m --ctl $ctl --chunk 20; done
  for m in cifar10 ffhq afhqv2; do sub reg_${m}_$ctl 00:30:00 $PY -I -u $D/scripts/regularity.py --model $m --ctl $ctl --chunk 50 --chunk-s 128; done
  sub reg_edm2_${ctl}_grad 00:40:00 $PY -I -u $D/scripts/regularity.py --model edm2 --ctl $ctl --parts grad --chunk 10
  sub reg_edm2_${ctl}_smooth 00:40:00 $PY -I -u $D/scripts/regularity.py --model edm2 --ctl $ctl --parts smooth --chunk-s 32
done
id=$(sbatch --parsable -A fheide --job-name=reg_report --output=$D/logs/reg_report.log --error=$D/logs/reg_report.log --time=01:05:00 --partition=cpu --mem=4G --dependency=afterany$ALL --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $PY -I $D/scripts/report.py")
echo "reg_report $id 01:05:00 afterany" >> $D/jobs.txt
cat $D/jobs.txt
