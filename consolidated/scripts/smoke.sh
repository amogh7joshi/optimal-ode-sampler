#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
K=consolidated
$PY -u $K/scripts/fidelity_edm.py --limit 50 --out /tmp/edm_smoke.json | tail -8
$PY -u $K/scripts/fidelity_sit.py --n 3
