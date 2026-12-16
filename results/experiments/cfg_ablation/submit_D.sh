#!/bin/bash
# CFG ablation part D (user directive, after A-C): S3 and S4 (MMD, free terminal where defined) at CFG 1.0 and 1.375, NFE 4/6,
# seeds 123-125; S2 comes from A. One job per run: train (30-min budget) -> FID-50k at the training CFG -> analyze_control.
# Walls from measured A runs (train 31 min, eval 20 min, analyze <=16 min) x1.5; --mem from MaxRSS 5.6G x2. Run from the repo root.
set -e
E=results/experiments/cfg_ablation; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
: > $E/jobs_D.txt
for g in 1.0 1.375; do for n in 4 6; do for sp in S3_unrestricted_weights S4_unrestricted_causal; do for s in 123 124 125; do
  tag=${sp%%_*}; name=g${g}_N${n}_mmd_${tag}_s${s}; ctl=$E/controls/$name.json
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=12G -t 01:45:00 -J cfgD_$name \
      --output=$E/logs/D_$name.log --error=$E/logs/D_$name.log --wrap "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
$PY scripts/train.py --model sit_cfg$g --nfe $n --seed $s --space $sp --objective mmd --out $ctl; \
$PY scripts/evaluate.py --model sit_cfg$g --control $ctl --out $E/scores/${name}_at$g.json; \
$PY scripts/analyze_control.py --model sit_cfg$g --control $ctl --out $E/analysis/$name.json")
  echo "$name $j" >> $E/jobs_D.txt
done; done; done; done
wc -l < $E/jobs_D.txt
