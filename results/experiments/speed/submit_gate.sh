#!/bin/bash
# Directive T 1c/1d: full-run gate of the adopted speed defaults (commit HEAD, OC_FAST default on).
# Training gate: S2 MMD seed 123 at NFE 4 with the old run's step count (SiT 887, EDM2 448 steps; endpoint study A1 seed 123),
# FID-10k (val noise) against the old seeds' spread (SiT 8.92-9.58, EDM2 9.88-10.29).
# Eval gate and timing: the old seed-123 S2 control re-scored with the fast eval (FID-10k vs its old val10k score; FID-50k
# seconds vs the old 50k scores' 974 s SiT / 1281 s EDM2), plus the old eval path (OC_FAST=0) timed on the same GPU type.
# Sharing: several processes of one step-timing config on one GPU. Walls: SiT train ~887 x 0.83 s + evals; x1.5 -> 1:00.
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/speed; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; EC=$M/results/experiments/endpoint/controls
mkdir -p $E/gate
for m in sit edm2; do
  steps=$([ $m = sit ] && echo 887 || echo 448); ctl=$E/gate/${m}_4steps_mmd_s2_freeendpoint_seed123_fast.json
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=32G -t 01:00:00 -J sp_gate_$m \
      --output=$E/logs/gate_$m.log --error=$E/logs/gate_$m.log --wrap "set -e; cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
$PY scripts/train.py --model $m --nfe 4 --seed 123 --space S2_full_history --steps $steps --out $ctl; \
$PY scripts/evaluate.py --model $m --control $ctl --noise val --count 10000 --no-dino --out $E/gate/${m}_fast_train_val10k.json; \
$PY scripts/evaluate.py --model $m --control $EC/${m}_N4_s123_A1.json --noise val --count 10000 --no-dino --out $E/gate/${m}_old_control_fast_eval_val10k.json; \
$PY scripts/evaluate.py --model $m --control $EC/${m}_N4_s123_A1.json --out $E/gate/${m}_old_control_fast_eval_50k.json; \
OC_FAST=0 $PY scripts/evaluate.py --model $m --control $EC/${m}_N4_s123_A1.json --out $E/gate/${m}_old_control_old_eval_50k.json")
  echo "gate_$m $j" >> $E/jobs.txt
done
cmd() { echo "$PY results/experiments/speed/speed_profile.py --mode train --model $1 --nfe 4 --configs '$2' --steps 20 --out $E/profile/share_$3.json"; }
for m in edm2 sit; do
  c=$([ $m = edm2 ] && echo "bf16" || echo "bf16,compile,fusedadam,nosync,cachebank,fchunk16")
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 01:00:00 -J sp_share_$m \
      --output=$E/logs/share_$m.log --error=$E/logs/share_$m.log --wrap "cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
$(cmd $m "$c" ${m}_x1_0); $(cmd $m "$c" ${m}_x2_0) & $(cmd $m "$c" ${m}_x2_1) & wait; $(cmd $m "$c" ${m}_x3_0) & $(cmd $m "$c" ${m}_x3_1) & $(cmd $m "$c" ${m}_x3_2) & wait")
  echo "share_$m $j" >> $E/jobs.txt
done
tail -4 $E/jobs.txt
