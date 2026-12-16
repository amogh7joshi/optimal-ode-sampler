#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:10:00
#SBATCH --job-name=oc_edm_sanity
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/ours_sanity.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/ours_sanity.log
set -x
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
R=$E/refs_sanity
$PY $E/scripts/make_refs_edm.py --splits calib --n 1000 --steps 100 --out-dir $R
$PY $E/scripts/make_refs_edm.py --splits val,test --n 64 --steps 100 --out-dir $R
D="$PY $E/scripts/design_edm.py --refs-dir $R --bank val"
$D --name sanity_ddim0_N3 --n 3 --init ddim --objective mse --budget-s 0
$D --name sanity_dpm2m0_N4 --n 4 --init dpm2m --objective mse --budget-s 0
$PY $E/scripts/run_arms.py --n 2000 --results /tmp/sanity_ours_$SLURM_JOB_ID.jsonl --arms euler:3,ctl_sanity_ddim0_N3:3,dpmpp2m:4,ctl_sanity_dpm2m0_N4:4
$D --name sanity_ddim_mse_N3 --n 3 --init ddim --objective mse --budget-s 120
$D --name sanity_mse_mmd_N3 --n 3 --init ctl:sanity_ddim_mse_N3 --objective mse_mmd --budget-s 15
$D --name sanity_mmd_N10 --n 10 --init ddimlsnr --objective mmd --budget-s 30
$PY $E/scripts/run_arms.py --n 2000 --results /tmp/sanity_ours_$SLURM_JOB_ID.jsonl --arms ctl_sanity_ddim_mse_N3:3
nvidia-smi --query-gpu=name,memory.used --format=csv
