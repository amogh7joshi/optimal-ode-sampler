#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_scratch.sh ; from the repo root
# Equal-budget, no warm start: mse, mse_mmd (joint, lam 10) and mmd, each optimised from Euler for 1800 s, CFG 1.375 all 4 channels, NFE 3-10; 50k ADM evals. Names g1375c4_s_<obj>_N<n>.
C=sit_xl2/controlled
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
GUID=g1375c4
sub() {
  name=$1; dep=$2; log=$3; tl=$4; shift 4
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export SIT_GUIDANCE=$GUID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
gwall() { echo "(1.3 * (465 + 27 * ($1 - 3)) + 120 + 59) / 60" | bc; }
for n in 3 4 5 6 8 10; do
  for obj in mse mse_mmd mmd; do
    t=${GUID}_s_${obj/_/}_N$n
    j=$(sub d_$t "" $C 00:36:00 $C/scripts/design2.py --name $t --n $n --init euler --objective $obj --bank teacher --budget-s 1800)
    echo -n "$j "
    for s in 0 1 2 3 4; do echo -n "$(sub g_${GUID}_ctl_${t}_$s afterok:$j $B $(gwall $n) $B/scripts/gen_arm.py --arm ctl_$t --cfg 1.375 --cfg-all-channels --shard $s --adm) "; done
  done
done
echo
