#!/bin/bash
# Part A (cost class, DINOv2 features, NFE 4, reference target): new cells only. One job per run: train (S2_full_history,
# backbone budget: SiT 30 min, EDM2 25 min) -> FID-50k + FD-DINOv2 -> held-out costs (heldout.py, test[:1000]).
# SiT (sit_cfg1.375): A2 energy, A3 feat_paired; EDM2: A2, A3, A4 mse. Fixed (default sigma_N: SiT 1e-5, EDM2 0.002) and free.
# Reused: SiT A1/A4 = cfg_ablation g1.375_N4_{mmd,mse}_{fixed,free}; EDM2 A1 = endpoint edm2_N4_s*_{A1 free, A2 fixed}.
# Walls: train ~35 + eval 16-21 + heldout ~5 min, x1.5. --mem from MaxRSS ~6G x2 (+CLIP/Inception headroom). Run from the repo root.
set -e
E=results/experiments/cost_feature_ablation; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
mkdir -p $E/logs $E/controls $E/scores $E/heldout
: > $E/jobs_A.txt
for m in sit_cfg1.375 edm2; do
  short=${m%%_*}; costs="energy feat_paired"; [ $m = edm2 ] && costs="energy feat_paired mse"
  for c in $costs; do for ep in fixed free; do for s in 123 124 125; do
    name=${short}_N4_${c}_${ep}_s${s}; ctl=$E/controls/$name.json
    j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=16G -t 01:35:00 -J cfa_$name \
        --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model $m --nfe 4 --seed $s --space S2_full_history --objective $c $([ $ep = fixed ] && echo --fixed-endpoint) --out $ctl; \
[ -f $E/scores/${name}_50k.json ] || $PY scripts/evaluate.py --model $m --control $ctl --out $E/scores/${name}_50k.json; \
$PY $E/heldout.py --control $ctl --out $E/heldout/$name.json")
    echo "$name $j" >> $E/jobs_A.txt
  done; done; done
done
wc -l < $E/jobs_A.txt
