#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --job-name=gs_ctl
# teacher data + released GS student through the port eval path; exits nonzero if N4 is not ~4.413 so dependent training never starts
O=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/gs_confound
PY="/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
T=/tmp/gs_ctl_${SLURM_JOB_ID:-local}; mkdir -p $T
$PY $O/scripts/teacher_cifar.py || exit 1
for n in ${NFES:-4 6}; do
  $PY $O/scripts/gas_cifar.py gen --nfe $n --ckpt $O/../vendor/b2/ckpt/gas/GS_NFE=$n --out $T/rel$n.npy --n ${NIMG:-50000} || exit 1
  EXP=""; [ $n = 4 ] && EXP="--expect 4.41334"
  $PY $O/scripts/fid_npy.py --npy $T/rel$n.npy --method released_via_port_N$n --nfe $n --notes "released GS edm/cifar10 student through gas_cifar.py eval path (official GAS code, our noise gen + edm_common.fid)" $EXP ${RES:+--results $RES} || exit 1
done
rm -rf $T
