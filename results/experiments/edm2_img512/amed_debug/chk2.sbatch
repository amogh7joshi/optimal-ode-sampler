#!/bin/bash
#SBATCH -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 -t 00:10:00 -J amedchk2 --output=edm2_img512/amed_debug/chk2.log --error=edm2_img512/amed_debug/chk2.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
for n in 4 5 6; do a=$((n%2)); $PY -I edm2_img512/scripts/learned_edm2.py amed --budget T --nfe $n --afs $a --kimg 10 --cap-s 100 | grep -a "traj"| tail -2; done
$PY -I edm2_img512/amed_debug/chk2.py
