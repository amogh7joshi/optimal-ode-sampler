#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -J toy2d_generic
#SBATCH --output=results/experiments/toy2d_generic/logs/run.log
#SBATCH --error=results/experiments/toy2d_generic/logs/run.log
# Generic src/ on the 8 toy backbones: train ours (N=4, seed 123, 1500 steps), score it and euler / ipndm / dpmpp2m at nfe 4.
# Submit from the repo root: sbatch results/experiments/toy2d_generic/run.sbatch
set -e
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/toy2d_generic
for ds in moons eight_gaussians checkerboard two_spirals; do
  for m in flow diffusion; do
    B=toy_${ds}_$m
    mkdir -p $E/$B
    $PY scripts/train.py --model $B --nfe 4 --seed 123 --steps 1500 --out $E/$B/N4_s123.json
    $PY scripts/evaluate.py --model $B --control $E/$B/N4_s123.json --count 100000 --out $E/$B/ours.json
    for s in euler ipndm dpmpp2m; do
      $PY scripts/evaluate.py --model $B --solver $s --nfe 4 --count 100000 --out $E/$B/$s.json
    done
  done
done
$PY $E/panel.py
