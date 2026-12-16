#!/bin/bash
# usage: bash sit_xl2/steps_sweep/scripts/submit_dss.sh ; from the repo root
# DSS full-history form trained with our pipeline at N 2,3,4,15 (fid -> dist) + FID-50k; Euler / AB2 uniform at all N; panels redone; score.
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
for n in 2 3 4 15; do
  F=$(sub ctl_dss_N${n}_fid "" $C $C/scripts/design.py --family dss --n $n --stage fid)
  D=$(sub ctl_dss_N${n}_dist afterok:$F $C $C/scripts/design.py --family dss --n $n --stage dist)
  ALL="$ALL${ALL:+:}$F:$D"; DES="$DES${DES:+:}$F:$D"
  for st in fid dist; do dep=$F; [ $st = dist ] && dep=$D
    for s in 0 1 2 3 4; do j=$(sub bc_dss_N${n}_${st}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_dss_N${n}_${st} --cfg 1.5 --shard $s); ALL=$ALL:$j; done
  done
done
for n in 2 3 4 5 10 15; do for a in euler ab2; do
  for s in 0 1 2 3 4; do j=$(sub bu_${a}_N${n}_$s "" $B $B/scripts/gen_arm.py --arm ${a}_N$n --cfg 1.5 --shard $s); ALL=$ALL:$j; done
done; done
P=$(sub sweep_panels2 afterok:$DES $O $O/scripts/panels.py); ALL=$ALL:$P
S=$(sub sweep_score2 afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ':' ','
