#!/bin/bash
# tiger3-vis (L4, GPU 1, no queue): FD-DINOv2 + FID-50k of the 3 surviving old-pipeline VGG controls (final_ours/vggfeat, AFHQv2 only).
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; export CUDA_VISIBLE_DEVICES=1
for s in 123 124 125; do /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python scripts/evaluate.py --model afhqv2 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/vggfeat/controls/vgg_N4_s${s}_ema.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/afhqv2_oldvgg_N4_s${s}_50k.json; done
