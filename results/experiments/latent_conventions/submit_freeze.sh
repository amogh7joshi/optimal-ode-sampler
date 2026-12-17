#!/bin/bash
# Directive B STEP 1 (freeze cells): S4 (MMD, the backbone's default cost and budget) on EDM2-S NFE 4 and 6, seeds 123-125:
# train (25-min budget, as the matched S2 runs results/experiments/endpoint/controls/edm2_N{4,6}_s<seed>_A1.json) -> FID-50k + FD-DINOv2.
# SiT NFE 4 and 6 S4 already exist with the same recipe as their S2 match (cfg_ablation part D, g1.375_N{4,6}_mmd_S4).
# Wall 1:15 from the endpoint study's EDM2 runs (train 25.9 + 50k eval 21.4 min) x1.5; --mem 8G from MaxRSS 3.6G x2.
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/latent_conventions; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
for n in 4 6; do for s in 123 124 125; do
  name=edm2_${n}steps_mmd_s4_seed$s; ctl=$E/controls/$name.json
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=8G -t 01:15:00 -J lc_$name \
      --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model edm2 --nfe $n --seed $s --space S4_unrestricted_causal --objective mmd --out $ctl; \
$PY scripts/evaluate.py --model edm2 --control $ctl --out $E/scores/${name}_50k.json")
  echo "$name $j" | tee -a $E/jobs.txt
done; done
