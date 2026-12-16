#!/bin/bash
# usage: bash sit_xl2/bench/scripts/submit.sh ; from the repo root
# screening = shard 0 (10k) per arm at CFG 1.5; DSS-10 reproduction at the authors' CFG 1.375 on all 5 shards (50k); then score.
O=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$O/logs/$name.log --error=$O/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $O/scripts/$*"
}
ALL=""
for a in ${ARMS:-dss5 dss6 dss8 dss10 unipc3_N5 unipc3_N10 ours2_N5 ours2_N10 ours3_N5 ours3_N10 ours2lam10_N5 ours3lam10_N5}; do
  j=$(sub b_${a} "" gen_arm.py --arm $a --cfg 1.5 --shard 0); ALL="$ALL${ALL:+:}$j"
done
for s in 0 1 2 3 4; do j=$(sub b_dss10_repro$s "" gen_arm.py --arm dss10 --cfg 1.375 --shard $s); ALL="$ALL:$j"; done
S=$(sub b_score afterany:$ALL score.py)
echo "$ALL:$S" | tr ':' ','
