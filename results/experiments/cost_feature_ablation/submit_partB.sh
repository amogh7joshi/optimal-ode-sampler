#!/bin/bash
# Part B (MMD cubic, free endpoint, S2_full_history, NFE 4 and 6): feature network x target, new cells only.
# Reference target: inception, clip (dino x reference reused: SiT cfg_ablation g1.375_N{4,6}_mmd_free, EDM2 endpoint edm2_N{4,6}_s*_A1).
# Data target: dino, inception (required). Usage: bash submit_partB.sh [EDM2_CLIP_BANK_JOBID]  (edm2 clip x reference waits for it)
# One job per run: train -> FID-50k + FD-DINOv2 -> heldout.py. Walls: train ~35 + eval <=26 + heldout ~2 min, x1.5. Run from the repo root.
set -e
E=results/experiments/cost_feature_ablation; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; CLIPJOB=$1
: > $E/jobs_B.txt
for cell in inception:reference clip:reference dino:data inception:data; do f=${cell%%:*}; t=${cell##*:}
  for m in sit_cfg1.375 edm2; do short=${m%%_*}; for n in 4 6; do for s in 123 124 125; do
    name=${short}_N${n}_mmd_${f}_${t}_s${s}; ctl=$E/controls/$name.json; dep=""
    [ $m = edm2 ] && [ $f = clip ] && [ -n "$CLIPJOB" ] && dep="--dependency=afterok:$CLIPJOB --kill-on-invalid-dep=yes"
    j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=16G -t 01:45:00 -J cfb_$name $dep \
        --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model $m --nfe $n --seed $s --space S2_full_history --objective mmd --features $f --target $t --out $ctl; \
[ -f $E/scores/${name}_50k.json ] || $PY scripts/evaluate.py --model $m --control $ctl --out $E/scores/${name}_50k.json; \
$PY $E/heldout.py --control $ctl --out $E/heldout/$name.json")
    echo "$name $j" >> $E/jobs_B.txt
  done; done; done
done
wc -l < $E/jobs_B.txt
