#!/bin/bash
# usage: bash sit_xl2/steps_sweep/scripts/submit.sh ; from the repo root
# new step counts 2,3,4,15: ours3 fid -> dist designs (controlled pipeline), FID-50k shards for ours3 fid/dist + UniPC-3; panels for 2,3,4,5,10,15; score.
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
  F=$(sub ctl_ours3_N${n}_fid "" $C $C/scripts/design.py --family ours3 --n $n --stage fid)
  D=$(sub ctl_ours3_N${n}_dist afterok:$F $C $C/scripts/design.py --family ours3 --n $n --stage dist)
  ALL="$ALL${ALL:+:}$F:$D"; DES="$DES${DES:+:}$F:$D"
  for st in fid dist; do dep=$F; [ $st = dist ] && dep=$D
    for s in 0 1 2 3 4; do j=$(sub bc_ours3_N${n}_${st}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_ours3_N${n}_${st} --cfg 1.5 --shard $s); ALL=$ALL:$j; done
  done
  for s in 0 1 2 3 4; do j=$(sub bu_unipc3_N${n}_$s "" $B $B/scripts/gen_arm.py --arm unipc3_N$n --cfg 1.5 --shard $s); ALL=$ALL:$j; done
done
P=$(sub sweep_panels afterok:$DES $O $O/scripts/panels.py); ALL=$ALL:$P
S=$(sub sweep_score afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ':' ','
