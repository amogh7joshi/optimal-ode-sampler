#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/smoke.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/smoke.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
E=edm_cifar
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python $E/scripts/run_arms.py --n 2000 --results /tmp/smoke_results.jsonl --arms edm_heun:35,ipndm:4,unipc3:6,heun_ds:6,deis3:6,dpm2:6,dpmpp2m:4,euler:3,ipndm:4:afs
