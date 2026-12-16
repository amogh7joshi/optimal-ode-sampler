#!/bin/bash
#SBATCH -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 -t 00:10:00 -J amedchk --output=edm2_img512/amed_debug/chk.log --error=edm2_img512/amed_debug/chk.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I edm2_img512/amed_debug/chk.py
