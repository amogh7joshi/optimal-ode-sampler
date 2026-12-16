#!/bin/bash
# tiger3-vis GPU 0 (lent by [T3] OCS): read-off of released GS/GAS N4 (CIFAR, AFHQv2) + FID-50k / FD-DINOv2 of each variant.
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; export CUDA_VISIBLE_DEVICES=0
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=results/experiments/pixel_gap/readoff
for m in cifar10 afhqv2; do for meth in gs gas; do
  $PY experiment/released_readoff.py --model $m --method $meth --nfe 4 --out $R/${m}_${meth}_N4 2>&1 | grep -v "warn\|xFormers\|pkg_resources"
done; done
for m in cifar10 afhqv2; do for meth in gs gas; do for v in readoff s_eq_a rowsum; do
  $PY scripts/evaluate.py --model $m --control $R/${m}_${meth}_N4_$v.json --out $R/${m}_${meth}_N4_${v}_50k.json 2>&1 | grep '^{'
done; done; done
