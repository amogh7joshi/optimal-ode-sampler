#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 00:40:00
#SBATCH -J pg_readoff_rest
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/readoff_rest.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/readoff_rest.log
# The 4 read-off evals whose tiger3-vis GPU-0 runner died silently (no output, no log line): FID-50k + FD-DINOv2, ~4-5 min each on H100.
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; R=results/experiments/pixel_gap/readoff
for t in cifar10_gas_N4_rowsum afhqv2_gs_N4_readoff afhqv2_gs_N4_s_eq_a afhqv2_gs_N4_rowsum; do
  [ -f $R/${t}_50k.json ] || /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python scripts/evaluate.py --model ${t%%_*} --control $R/$t.json --out $R/${t}_50k.json
done
