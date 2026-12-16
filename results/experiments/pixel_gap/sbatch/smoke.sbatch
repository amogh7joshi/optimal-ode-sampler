#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J pg_smoke
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/smoke.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/smoke.log
# Feature banks (kept) + a few optimizer steps of every new option (smoke folder deleted after).
set -x
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/pixel_gap
for m in cifar10 afhqv2 ffhq; do $PY scripts/make_feature_bank.py --model $m --features vgg16; done
$PY scripts/make_feature_bank.py --model cifar10 --features ssl_r18
S=$E/smoke
$PY scripts/train.py --model cifar10 --nfe 4 --steps 50 --out $S/base.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 50 --afs --checkpoints 20,40 --out $S/afs.json
$PY scripts/evaluate.py --model cifar10 --control $S/afs.json --count 1000 --no-dino --out $S/afs_score.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 10 --batch 256 --out $S/b256.json
$PY scripts/train.py --model afhqv2 --nfe 4 --steps 10 --batch 256 --out $S/b256_afhq.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 25 --features vgg16 --out $S/vgg.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 25 --features ssl_r18 --out $S/ssl.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 25 --objective lpips --out $S/lpips.json
$PY scripts/train.py --model cifar10 --nfe 4 --steps 25 --objective lpips_mmd --out $S/lpips_mmd.json
$PY scripts/first_step_sensitivity.py --model cifar10 --control $S/base.json --out $S/sens.json
