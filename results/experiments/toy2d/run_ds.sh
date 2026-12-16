#!/bin/bash
# Full moons pipeline for one dataset: nets + ours (LR 0.02, IT 1500, MMD 'dist' cost) -> 17 sampler runs -> held-out W2.
# Baseline LRs exactly as the moons run: 0.01 (base.py default) for all learned baselines except AMED and BezierFlow (0.05).
set -u; export DS=$1; cd "$(dirname "$0")"; mkdir -p $DS/out $DS/logs
export OMP_NUM_THREADS=${THREADS:-4}
COSTS=dist LR=0.02 IT=1500 python3 -W ignore core.py > $DS/logs/core.txt 2>&1 || { echo "core failed $DS"; exit 1; }
run(){ m=$1; meth=$2; lr=0.01; [[ $meth == amed || $meth == bezier ]] && lr=0.05
  LR=$lr OMP_NUM_THREADS=1 python3 -W ignore base.py $m $meth > $DS/logs/${m}_${meth}.txt 2>&1 || echo "FAILED $m $meth" >> $DS/logs/failed.txt; }
for meth in euler100 ours euler4 dpmpp ipndm gits ld3 amed gs gas; do run diffusion $meth & done
for meth in euler100 ours euler4 dpmpp ipndm dss bezier; do run flow $meth & done
wait
echo done $DS
