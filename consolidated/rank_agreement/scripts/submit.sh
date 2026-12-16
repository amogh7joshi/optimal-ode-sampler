#!/bin/bash
# submits all rank-agreement jobs; prints name:id lines to jobs.txt
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
O=consolidated/rank_agreement
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
J=$O/jobs.txt; : > $J
sub() { # name wall dep cmd
  local dep=""; [ -n "$3" ] && dep="--dependency=$3"
  local id=$(sbatch --parsable -A fheide --gres=gpu:1 --cpus-per-task=8 --mem=64G --exclude=tiger-g06c1g4 -t $2 -J $1 $dep --output=$O/logs/$1.log --error=$O/logs/$1.log \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $4")
  echo "$1:$2:$id" >> $J; echo $id
}
R="$PY -I -u $O/scripts/ra_run.py"
ALL=""
for m_np in sit:6 flowdcn:4 edm2:10 cifar:2 ffhq:2 afhq:2; do
  m=${m_np%:*}; k=${m_np#*:}
  for ((p=0;p<k;p++)); do ALL="$ALL:$(sub ra_${m}_$p 00:40:00 "" "$R --model $m --part $p --nparts $k")"; done
done
B0=$(sub ra_dit_bank0 00:40:00 "" "$R --model dit --bank-dit-half 0"); B1=$(sub ra_dit_bank1 00:40:00 "" "$R --model dit --bank-dit-half 1")
for p in 0 1; do ALL="$ALL:$(sub ra_dit_$p 00:40:00 afterok:$B0:$B1 "$R --model dit --part $p --nparts 2")"; done
RID=$(sbatch --parsable -A fheide --cpus-per-task=4 --mem=16G -t 01:05:00 -J ra_report --dependency=afterany$ALL --output=$O/logs/ra_report.log --error=$O/logs/ra_report.log \
  --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $PY -I $O/scripts/ra_report.py")
echo "ra_report:01:05:00:$RID" >> $J
