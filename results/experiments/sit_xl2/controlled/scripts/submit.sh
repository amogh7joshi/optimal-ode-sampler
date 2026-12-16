#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit.sh ; from the repo root
# refs -> fid designs (3 families x N 5,10) -> dist designs -> FID-50k shards via bench/gen_arm.py (arm ctl_<name>) -> score
O=sit_xl2/controlled
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; log=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
R=$(sub ctl_refs "" $O $O/scripts/refs.py)
ALL=$R
for n in 5 10; do for f in ours2 ours3 dss; do
  F=$(sub ctl_${f}_N${n}_fid afterok:$R $O $O/scripts/design.py --family $f --n $n --stage fid); ALL=$ALL:$F
  D=$(sub ctl_${f}_N${n}_dist afterok:$F $O $O/scripts/design.py --family $f --n $n --stage dist); ALL=$ALL:$D
  for st in fid dist; do dep=$F; [ $st = dist ] && dep=$D
    for s in 0 1 2 3 4; do j=$(sub bc_${f}_N${n}_${st}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_${f}_N${n}_${st} --cfg 1.5 --shard $s); ALL=$ALL:$j; done
  done
done; done
S=$(sub bc_score afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ':' ','
