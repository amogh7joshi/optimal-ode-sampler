#!/bin/bash
# FID + FD-DINOv2 for a released GAS/GS student: DS=cifar10|ffhq|afhqv2; usage: dino_gas.sh <GAS|GS> <nfe>...; generates PNGs in node-local /tmp (deleted), appends rows to the dataset results.jsonl
A=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
V=$A/edm_cifar/vendor/b2; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTHONPATH=$V/pylib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 30000))
T=/tmp/${SLURM_JOB_ID:-local}; mkdir -p $T; arm=$1; shift
for n in "$@"; do
  if [ $DS = cifar10 ]; then CFG=cifar10; CK=$V/ckpt/gas/${arm}_NFE=$n; B=500; else CFG=$DS; CK=$A/edm_ffhq_afhq/ckpt/gas_hf/edm/$DS/${arm}_NFE=$n; B=250; fi
  cd $V/GAS && rm -rf $T/o && $PY generate.py --config=configs/edm/$CFG.yaml --outdir=$T/o --seeds=50000-99999 --batch=$B --steps=$n --checkpoint_path=$CK || exit 1
  (cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && $PY -I $A/edm_cifar/scripts/dino_metric.py png --dir $T/o/images --method $arm --nfe $n --seeds 50000-99999) || exit 1
  rm -rf $T/o
done
rm -rf $T
