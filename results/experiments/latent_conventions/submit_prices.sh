#!/bin/bash
# Directive B STEP 2: convention prices at the trained S2 samplers of the endpoint study (free endpoint A1 = the paper solver;
# fixed endpoint A2 = the base where the endpoint convention binds), SiT and EDM2, NFE 4 and 6, seeds 123-125. No training.
# Wall 1:30 (unmeasured at full size: a 16-noise smoke took 4.5 min on an L4, mostly the 64-noise finite differences); mem 16G.
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/latent_conventions; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
for m in sit edm2; do for n in 4 6; do for s in 123 124 125; do for arm in A1 A2; do
  name=prices_${m}_N${n}_s${s}_$arm
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=16G -t 01:30:00 -J lc_$name \
      --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; cd $WT; \
$PY results/experiments/latent_conventions/prices.py --model $m --control $M/results/experiments/endpoint/controls/${m}_N${n}_s${s}_$arm.json --out $E/prices/${m}_N${n}_s${s}_$arm.json")
  echo "$name $j" >> $E/jobs.txt
done; done; done; done
grep -c prices_ $E/jobs.txt
