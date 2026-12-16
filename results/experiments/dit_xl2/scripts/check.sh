#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for i in $(seq 40); do [ -f dit_xl2/ckpt/dl.flag ] && break; sleep 5; done
G=dit_xl2/scripts/gen_arm_dit.py
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u $G --arm ddim250 --limit 125 && /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u $G --arm euler_N10 --limit 125 && /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u $G --arm unipc3_N5 --limit 125 && /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u $G --arm heun_N6 --limit 125
