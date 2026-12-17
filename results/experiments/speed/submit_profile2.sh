#!/bin/bash
# Directive T PART 1, round 2 (after round 1: the VAE decode is ~66% of an EDM2 step; EDM2's own fp16 fails the gradient gate,
# so EDM2 speedups are retested on the bf16-autocast base; EDM2 eval at a batch that fits; seeds sharing one GPU).
# Walls from round 1 (train jobs 24-32 min, eval 4-10 min) x1.5; mem 32G.
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/speed; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
EDM2_TRAIN="fp32;bf16;bf16,fchunk8;bf16,fchunk16;bf16,fchunk32;bf16,fchunk8,nodeckpt;bf16,fchunk8,chlast;bf16,sdpa;bf16,fusedadam;bf16,nosync;bf16,cachebank;bf16,nockpt;bf16,fchunk16,chlast,sdpa,fusedadam,nosync,cachebank;bf16,fchunk16,nodeckpt,chlast,sdpa,fusedadam,nosync,cachebank"
SIT_TRAIN="fp32;bf16,compile,fusedadam,nosync,cachebank;bf16,compile,fusedadam,nosync,cachebank,fchunk16;bf16,compile,fusedadam,nosync,cachebank,fchunk64;bf16,compile,fusedadam,nosync,cachebank,chlast;bf16,compile,fusedadam,nosync,cachebank,nodeckpt,fchunk16"
EDM2_EVAL="fp32,fchunk8,batch32;tf32,edm2fp16,fchunk8,batch64;tf32,fchunk8,batch64;bf16,tf32,fchunk8,batch64;bf16,tf32,fchunk16,batch64;bf16,tf32,sdpa,fchunk16,batch128;bf16,tf32,sdpa,chlast,fchunk16,batch128"
SIT_EVAL="fp32;tf32;bf16,tf32;bf16,tf32,fchunk64,batch250;bf16,tf32,compile,fchunk64,batch250;bf16,tf32,chlast,fchunk64,batch250"
job() {  # name model nfe mode configs [wall]
  local cmds="" IFS=';'
  for c in $5; do cmds="$cmds $PY results/experiments/speed/speed_profile.py --mode $4 --model $2 --nfe $3 --configs '$c' --out $E/profile/$1.json --base $E/profile/$1_base.pt;"; done
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=32G -t ${6:-00:50:00} -J sp_$1 \
      --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $cmds")
  echo "$1 $j" >> $E/jobs.txt
}
job r2_train_edm2_N4 edm2 4 train "$EDM2_TRAIN" 01:00:00
job r2_train_edm2_N6 edm2 6 train "fp32;bf16;bf16,fchunk16,chlast,sdpa,fusedadam,nosync,cachebank;bf16,fchunk16,nodeckpt,chlast,sdpa,fusedadam,nosync,cachebank"
job r2_train_sit_N4 sit 4 train "$SIT_TRAIN"
job r2_train_sit_N6 sit 6 train "fp32;bf16,compile,fusedadam,nosync,cachebank;bf16,compile,fusedadam,nosync,cachebank,chlast;bf16,compile,fusedadam,nosync,cachebank,nodeckpt,fchunk16"
job r2_eval_edm2_N4 edm2 4 eval "$EDM2_EVAL"
job r2_eval_sit_N4 sit 4 eval "$SIT_EVAL"
# several seeds on one GPU: EDM2 bf16 base (15 GB each), 1 / 2 / 4 concurrent processes, plain step time per process
cmd() { echo "$PY results/experiments/speed/speed_profile.py --mode train --model edm2 --nfe 4 --configs 'bf16,fchunk16' --steps 20 --out $E/profile/share_$1.json"; }
j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=16 --mem=64G -t 00:50:00 -J sp_share \
    --output=$E/logs/share.log --error=$E/logs/share.log --wrap "cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
$(cmd x1_0); $(cmd x2_0) & $(cmd x2_1) & wait; $(cmd x4_0) & $(cmd x4_1) & $(cmd x4_2) & $(cmd x4_3) & wait")
echo "share $j" >> $E/jobs.txt
tail -7 $E/jobs.txt
