#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
# usage: sbatch --job-name=gs_portN4 run_train.sh 4 ; resumable (rerun the same command), then 50k FID of the EMA student
O=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/gs_confound
PY="/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
n=$1; T=/tmp/gs_port_${SLURM_JOB_ID:-local}; mkdir -p $T
$PY $O/scripts/gas_cifar.py train --nfe $n ${ITERS:+--iters $ITERS} || exit 1
$PY $O/scripts/gas_cifar.py gen --nfe $n --ckpt $O/data/gs_port_N$n.pt --trained --out $T/p$n.npy || exit 1
$PY $O/scripts/fid_npy.py --npy $T/p$n.npy --method gs_port_N$n --nfe $n --notes "GS trained with our EDM2-port recipe on EDM CIFAR-10: Heun-64 teacher x1400 (seeds 5000000+), batch 8, 30000 it, lr 1e-3, EMA 0.999, loss_lpips; see gs_confound/README.md" || exit 1
rm -rf $T
