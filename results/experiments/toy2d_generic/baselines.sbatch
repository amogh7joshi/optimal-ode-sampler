#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -J toy2d_baselines
#SBATCH --output=results/experiments/toy2d_generic/logs/baselines.log
#SBATCH --error=results/experiments/toy2d_generic/logs/baselines.log
# Learned baselines through their official code (src/learned_baselines.py), nfe 4, seed 123, official budgets (all are
# iteration / round based: GITS 256-trajectory DP, LD3 rounds 2+5, GS 10000 iterations, DSS 12500, BezierFlow 5 rounds).
# 1. Toys: diffusion gits ld3 gs, flow dss bezier -> <backbone>/<method>.ctl.json (+ official-vs-read-off check inside),
#    scored with --count 100000 -> <backbone>/<method>.json.
# 2. Images: official-vs-read-off checks on cifar10 for gits ld3 gs gas (short training) and dss bezier on sit; AMED
#    (no tableau) adapter-vs-raw-EDM check, training smoke and an evaluate.py pass through its official sampler.
# 3. panel_baselines.png. Submit from the repo root: sbatch results/experiments/toy2d_generic/baselines.sbatch
set -u
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/toy2d_generic
I=$E/image_smoke
for ds in moons eight_gaussians checkerboard two_spirals; do
  for m in diffusion flow; do
    B=toy_${ds}_$m
    methods="gits ld3 gs"; [ $m = flow ] && methods="dss bezier"
    for meth in $methods; do
      $PY -W ignore scripts/train_baseline.py --model $B --method $meth --nfe 4 --seed 123 --out $E/$B/$meth.ctl.json || { echo "FAILED train $B $meth"; continue; }
      $PY -W ignore scripts/evaluate.py --model $B --control $E/$B/$meth.ctl.json --count 100000 --out $E/$B/$meth.json || echo "FAILED eval $B $meth"
    done
  done
done
$PY -W ignore $E/panel_baselines.py
