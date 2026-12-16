#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
export PYTHONPATH=third_party/pot:$PYTHONPATH
R=results/experiments/cfg_baselines
for g in 1.0 2.0; do
/usr/bin/time -v /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python scripts/train_baseline.py --model sit_cfg$g --method dss --nfe 4 --seed 123 --steps 130 --out $R/tmp/dss_timed130_g$g.json
done
