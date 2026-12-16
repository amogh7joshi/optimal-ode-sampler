#!/bin/bash
# 16 designs (T1..T4 x NFE 4,6 x seeds 123,124; 1 per job) then 2 shard evals each (afterok; the last shard merges and appends the results.jsonl row); prints all job ids
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
cd $ROOT
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
declare -A OBJ=([T1]=mmd_cls [T2]=sinkhorn [T3]=mmd_rbf [T4]=mmd_patch)
WD=${WD:-35}
ALL=""
sb() { # name wall dep cmd
  local log=$X/terminal_v2/logs/$1.log
  sbatch --parsable -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 --exclude=tiger-g06c1g4, -t 00:$2:00 -J $1 ${3:+--dependency=afterok:$3 --kill-on-invalid-dep=yes} --output=$log --error=$log --wrap="cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && $4"
}
for t in T1 T2 T3 T4; do for n in 4 6; do for s in 123 124; do
  name=tv_${t}_N${n}_s${s}
  did=$(sb d_$name $WD "" "$PY -I $X/scripts/design_edm2.py --name $name --method ours_$name --objective ${OBJ[$t]} --n $n --seed $s --mb 32 --budget-s 1500")
  ALL="$ALL $did"
  ew=$([ $n = 4 ] && echo 22 || echo 24)
  for i in 0 1; do
    eid=$(sb e_${name}_s$i $ew $did "$PY -I $X/scripts/oc_edm2.py shard --control $name --shard $i --nshards 2 --num-images 50000 --out $X/feats/${name}_shard$i.npz")
    ALL="$ALL $eid"
  done
done; done; done
echo $ALL
