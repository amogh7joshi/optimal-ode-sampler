#!/bin/bash
# Submit the coupling-gap runs from a clean snapshot of the code: bash submit.sh SNAPSHOT_DIR OUT_DIR   (12 teacher jobs, then 8 evaluation jobs)
set -e
S=$1; O=$2; mkdir -p $O/logs
RUN="cd $S; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1; /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python results/experiments/coupling_gap/run.py"
sub() { sbatch --parsable -A fheide --gres=gpu:h100:1 --cpus-per-task=$1 --mem=$2 -t $3 -J $4 --output=$O/logs/$4.log --error=$O/logs/$4.log "${@:6}" --wrap "set -e; $RUN $5 --out $O"; }
for m in sit edm2; do
  T=""
  for k in 0 1 2 3 4 5; do j=$(sub 4 32G 01:10:00 cg_teacher_${m}_$k "teacher --model $m --set $k"); T=$T:$j; echo "teacher_${m}_$k $j"; done
  for n in 4 6; do
    f=$([ $n = 4 ] && echo --floor || true)
    j=$(sub 8 48G $([ $m = sit ] && echo 03:00:00 || echo 04:30:00) cg_eval_${m}_${n}_paired "eval --model $m --nfe $n --arms base,paired_fixed,paired_free $f" --dependency=afterok$T); echo "eval_${m}_${n}_paired $j"
    j=$(sub 8 48G $([ $m = sit ] && echo 03:30:00 || echo 04:30:00) cg_eval_${m}_${n}_mmd "eval --model $m --nfe $n --arms mmd_fixed,mmd_free,final" --dependency=afterok$T); echo "eval_${m}_${n}_mmd $j"
  done
done
