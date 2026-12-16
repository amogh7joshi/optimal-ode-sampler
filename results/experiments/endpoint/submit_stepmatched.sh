#!/bin/bash
# Step-matched high-NFE retrain (user 2026-12-15): 600 optimizer steps (NFE 10 got SiT ~416, EDM2 ~330 in the wall budget),
# NFE 16/24/32 x {edm2, sit}; A1 free endpoint seeds 123-125, A2 fixed endpoint seed 123. Then post: val10k FID, held-out MMD (n 1000),
# A2 sensitivity (n 256). Run from the repo root. Writes results/experiments/endpoint/jobs_stepmatched.txt.
set -e
E=results/experiments/endpoint; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; STEPS=600
declare -A SPS=( [sit16]=6.7 [sit24]=9.7 [sit32]=12.8 [edm216]=5.7 [edm224]=7.3 [edm232]=9.7 )  # s/step from the wall-budget runs
COMMON="-A fheide --nice=0 --cpus-per-task=8 --mem=64G --gres=gpu:1 --exclude=tiger-g06c1g4"
: > $E/jobs_stepmatched.txt
for m in edm2 sit; do for n in 16 24 32; do for spec in A1:123 A1:124 A1:125 A2:123; do
  arm=${spec%%:*}; s=${spec##*:}; name=${m}_N${n}_s${s}_${arm}_st${STEPS}; ctl=$E/controls/$name.json
  fix=$([ $arm = A2 ] && echo "--fixed-endpoint" || true)
  t=$(python3 -c "print(int(1.4*$STEPS*${SPS[$m$n]}/60)+15)")
  tr=$(sbatch --parsable $COMMON -J ep_${name}_train -t $t --output=$E/logs/${name}_train.log --error=$E/logs/${name}_train.log \
       --wrap "set -e; $PY scripts/train.py --model $m --nfe $n --seed $s --space S2_full_history $fix --steps $STEPS --out $ctl")
  post="$PY scripts/evaluate.py --model $m --control $ctl --noise val --count 10000 --out $E/scores/${name}_val10k.json; $PY scripts/endpoint_sensitivity.py --model $m --control $ctl --n 1000 --out $E/mmd/$name.json"
  [ $arm = A2 ] && post="$post; $PY scripts/endpoint_sensitivity.py --model $m --control $ctl --n 256 --out $E/sens/$name.json"
  po=$(sbatch --parsable $COMMON -J ep_${name}_post -t 150 --dependency=afterok:$tr --kill-on-invalid-dep=yes --output=$E/logs/${name}_post.log --error=$E/logs/${name}_post.log --wrap "set -e; $post")
  echo "$name $tr $po" >> $E/jobs_stepmatched.txt
done; done; done
wc -l $E/jobs_stepmatched.txt
