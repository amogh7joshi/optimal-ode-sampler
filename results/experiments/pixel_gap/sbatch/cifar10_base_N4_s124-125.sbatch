#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -J pg_cifar10_base_N4_s124-125
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_base_N4_s124-125.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_base_N4_s124-125.log
set -o pipefail; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; pids=()
( set -e
  [ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s124.json ] || $PY scripts/train.py --model cifar10 --nfe 4 --seed 124 --steps 5800  --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s124.json
  $PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s124.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_base_N4_s124_50k.json
  $PY scripts/first_step_sensitivity.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s124.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_base_N4_s124_firststep.json
) 2>&1 | grep --line-buffered -v 'xFormers\|warnings.warn' | sed -u 's/^/[s124] /' & pids+=($!)
( set -e
  [ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s125.json ] || $PY scripts/train.py --model cifar10 --nfe 4 --seed 125 --steps 5800  --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s125.json
  $PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s125.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_base_N4_s125_50k.json
  $PY scripts/first_step_sensitivity.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_base_N4_s125.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_base_N4_s125_firststep.json
) 2>&1 | grep --line-buffered -v 'xFormers\|warnings.warn' | sed -u 's/^/[s125] /' & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
