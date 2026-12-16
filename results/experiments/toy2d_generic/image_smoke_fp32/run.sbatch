#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 00:45:00
#SBATCH -J image_smoke_fp32
#SBATCH --output=results/experiments/toy2d_generic/logs/image_smoke_fp32.log
#SBATCH --error=results/experiments/toy2d_generic/logs/image_smoke_fp32.log
# Learned baselines through their official code (src/learned_baselines.py), nfe 4, seed 123, official budgets (all are
# iteration / round based: GITS 256-trajectory DP, LD3 rounds 2+5, GS 10000 iterations, DSS 12500, BezierFlow 5 rounds).
# 1. Toys: diffusion gits ld3 gs, flow dss bezier -> <backbone>/<method>.ctl.json (+ official-vs-read-off check inside),
#    scored with --count 100000 -> <backbone>/<method>.json.
# 2. Images: official-vs-read-off checks on cifar10 for gits ld3 gs gas (short training) and dss bezier on sit; AMED
# 3. panel_baselines.png. Submit from the repo root: sbatch results/experiments/toy2d_generic/baselines.sbatch
set -u
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/toy2d_generic
I=$E/image_smoke_fp32
$PY -W ignore $I/no_tf32.py --model cifar10 --method gits --nfe 4 --out $I/gits.ctl.json || echo "FAILED gits"
$PY -W ignore $I/no_tf32.py --model cifar10 --method ld3 --nfe 4 --steps 5 --out $I/ld3.ctl.json || echo "FAILED ld3"
$PY -W ignore $I/no_tf32.py --model cifar10 --method gs --nfe 4 --steps 30 --out $I/gs.ctl.json || echo "FAILED gs"
$PY -W ignore $I/no_tf32.py --model cifar10 --method gas --nfe 4 --steps 5 --out $I/gas.ctl.json || echo "FAILED gas"
$PY -W ignore $I/no_tf32.py --model cifar10 --method amed --nfe 5 --steps 4 --out $I/amed.ctl.json || echo "FAILED amed"
$PY -W ignore $I/no_tf32.py --model sit --method dss --nfe 4 --steps 5 --out $I/dss_sit.ctl.json || echo "FAILED dss"
$PY -W ignore $I/no_tf32.py --model sit --method bezier --nfe 4 --steps 2 --out $I/bezier_sit.ctl.json || echo "FAILED bezier"
