#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_objectives.sh ; from the repo root
# GAS-style adversarial terminal cost (design_adv.py), N 3,4,5,10, from ours3_N*_fid; screening FID-10k; then score.
# (header below kept from) Wave A of the terminal-objective study (3-velocity family unless noted), every stage 20 min from the same stage-1 fidelity checkpoint:
#  A objectives  N 3,4,5,10: mse (fid-only, equal budget), mmd teacher, mmd real, mse+mmd real, traj, traj+mmd teacher  (mse+mmd teacher = ours3_N*_dist)
#  B lambda sweep N 3,4,5,10: mse+mmd teacher, lambda 0.1, 1, 100 (10 exists, 0 = obj_mse)
#  C released DSS N 5,10: + fidelity-only, + mse+mmd teacher (lambda 10), DSS family, init from published coefficients
#  D seeds 32, 33 (new calibration noises + optimiser seed) N 3,4,5: fid (Euler init) -> {mse, mse+mmd teacher}
# Screening FID-10k (shard 0) for A/B; FID-50k for obj_mse_N3-5, C and D (seed-30 counterparts exist); then score.
C=sit_xl2/controlled
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; log=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
design() { name=$1; dep=$2; shift 2; sub d_$name "$dep" $C $C/scripts/design_adv.py --name $name "$@"; }
gen() { arm=$1; dep=$2; shards=$3; for s in $shards; do j=$(sub g_${arm}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_$arm --cfg 1.5 --shard $s); ALL=$ALL:$j; done; }
ALL=""
for n in 3 4 5 10; do
  j=$(design obj_mseadv_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mse_adv --lam 1); ALL="$ALL${ALL:+:}$j"; gen obj_mseadv_N$n $j 0
  j=$(design obj_adv_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective adv); ALL=$ALL:$j; gen obj_adv_N$n $j 0
done
S=$(sub score_adv afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ":" ","
