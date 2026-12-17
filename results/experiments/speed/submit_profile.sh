#!/bin/bash
# Directive T PART 1a/1b: speed profile on one H100 per (model, NFE, mode); one process per config (clean memory), the fp32
# config first (gate reference). Wall 1:30 (unmeasured on H100; ~12 configs x (model load + compile + 25 steps)); mem 32G.
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/speed; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
mkdir -p $E/logs $E/profile
SIT_TRAIN="fp32;tf32;bf16;tf32,compile;tf32,nockpt;tf32,fusedadam;tf32,nosync;tf32,cachebank;tf32,batch64;tf32,batch128;tf32,nockpt,batch64;bf16,compile,fusedadam,nosync,cachebank;bf16,compile,fusedadam,nosync,cachebank,batch64"
EDM2_TRAIN="fp32;tf32,edm2fp16;tf32;bf16;tf32,edm2fp16,sdpa;tf32,edm2fp16,compile;tf32,edm2fp16,nockpt;tf32,edm2fp16,fusedadam;tf32,edm2fp16,nosync;tf32,edm2fp16,cachebank;tf32,edm2fp16,batch64;bf16,sdpa,compile,fusedadam,nosync,cachebank;tf32,edm2fp16,sdpa,compile,fusedadam,nosync,cachebank"
SIT_EVAL="fp32;tf32;bf16;tf32,batch250;tf32,batch500;bf16,batch500;bf16,compile,batch500"
EDM2_EVAL="fp32;tf32,edm2fp16;bf16;tf32,edm2fp16,sdpa;tf32,edm2fp16,batch128;tf32,edm2fp16,sdpa,batch128;bf16,sdpa,batch128"
job() {  # name model nfe mode configs
  local cmds="" IFS=';'
  for c in $5; do cmds="$cmds $PY results/experiments/speed/speed_profile.py --mode $4 --model $2 --nfe $3 --configs '$c' --out $E/profile/$1.json --base $E/profile/$1_base.pt;"; done
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=32G -t 01:30:00 -J sp_$1 \
      --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $cmds")
  echo "$1 $j" >> $E/jobs.txt
}
job train_sit_N4 sit 4 train "$SIT_TRAIN"
job train_sit_N6 sit 6 train "$SIT_TRAIN"
job train_edm2_N4 edm2 4 train "$EDM2_TRAIN"
job train_edm2_N6 edm2 6 train "$EDM2_TRAIN"
job eval_sit_N4 sit 4 eval "$SIT_EVAL"
job eval_edm2_N4 edm2 4 eval "$EDM2_EVAL"
cat $E/jobs.txt
