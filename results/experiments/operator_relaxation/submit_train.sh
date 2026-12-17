#!/bin/bash
# Controls the operator-relaxation study needs that cfg_ablation / final_ours do not have (SiT-XL/2, CFG 1.375, train from scratch
# from the Euler start, 30-min budget, src/shooting.py defaults): paired latent MSE in S4 at N 4, 6 and in S2 (free endpoint) at
# N 3, 5, 8; seeds 123-125. Runs from the main checkout (train.py unchanged there). One log per job. Prints job ids.
# Walls: measured 31 min (cfg_ablation train) x 1.5; mem: measured MaxRSS 5.8 GB x 2.
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=results/experiments/operator_relaxation
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
cd $ROOT && mkdir -p $E/logs $E/controls
sub() {  # name, extra train args
  sbatch --parsable -A fheide --nice=0 -J "opr_$1" -t 47 --cpus-per-task=8 --mem=12G --gres=gpu:1 --exclude=tiger-g06c1g4 \
    --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $PY scripts/train.py --model sit_cfg1.375 $2 --objective mse --out $E/controls/$1.json"
}
for s in 123 124 125; do
  for n in 4 6; do sub sit_${n}steps_latentmse_s4_seed$s "--nfe $n --seed $s --space S4_unrestricted_causal"; done
  for n in 3 5 8; do sub sit_${n}steps_latentmse_s2_freeendpoint_seed$s "--nfe $n --seed $s --space S2_full_history"; done
done
