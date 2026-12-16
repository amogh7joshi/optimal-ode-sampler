#!/bin/bash
# two <=10 min fp32 checks (TF32 off in-script); one log per job
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
F=formulations
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sbatch --wait -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 -t 00:10:00 -J form_sit --output=$F/form_sit.log --error=$F/form_sit.log --wrap="$PY -I $F/scripts/check_sit.py" &
sbatch --wait -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 -t 00:10:00 -J form_edm2 --output=$F/form_edm2.log --error=$F/form_edm2.log --wrap="$PY -I $F/scripts/check_edm2.py" &
wait
