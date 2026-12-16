#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
export PYTHONPATH=third_party/pot:$PYTHONPATH
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python results/experiments/cfg_baselines/scripts/gas_gate.py sit_cfg1.375 4 results/experiments/cfg_baselines/gas/gate_N4.json
