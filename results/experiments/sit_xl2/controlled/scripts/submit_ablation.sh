#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_ablation.sh ; from the repo root
# ablation at N 3,4,5,10: tonly (learned timesteps, Euler weights) and wonly (uniform timesteps, learned 3-velocity weights); fid -> dist; FID-50k; score.
C=sit_xl2/controlled
B=sit_xl2/bench
O=sit_xl2/steps_sweep
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; log=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
ALL=""; DES=""
for n in 3 4 5 10; do for fam in tonly wonly; do
  F=$(sub ctl_${fam}_N${n}_fid "" $C $C/scripts/design.py --family $fam --n $n --stage fid)
  D=$(sub ctl_${fam}_N${n}_dist afterok:$F $C $C/scripts/design.py --family $fam --n $n --stage dist)
  ALL="$ALL${ALL:+:}$F:$D"; DES="$DES${DES:+:}$F:$D"
  for st in fid dist; do dep=$F; [ $st = dist ] && dep=$D
    for s in 0 1 2 3 4; do j=$(sub bc_${fam}_N${n}_${st}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_${fam}_N${n}_${st} --cfg 1.5 --shard $s); ALL=$ALL:$j; done
  done
done; done
S=$(sub abl_score afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ":" ","
