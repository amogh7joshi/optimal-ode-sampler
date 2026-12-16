#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_objectives.sh ; from the repo root
# MMD-only follow-up: teacher MMD only from Euler (no MSE stage, 40-min single stage = same total budget) at N 3,4,5,10;
# teacher MMD only from the released DSS coefficients at N 5,10 (20 min, as dssrel_*). All FID-50k; then score.
# (header below kept from) Wave A of the terminal-objective study (3-velocity family unless noted), every stage 20 min from the same stage-1 fidelity checkpoint:
#  A objectives  N 3,4,5,10: mse (fid-only, equal budget), mmd teacher, mmd real, mse+mmd real, traj, traj+mmd teacher  (mse+mmd teacher = ours3_N*_dist)
#  B lambda sweep N 3,4,5,10: mse+mmd teacher, lambda 0.1, 1, 100 (10 exists, 0 = obj_mse)
#  C released DSS N 5,10: + fidelity-only, + mse+mmd teacher (lambda 10), DSS family, init from published coefficients
#  D seeds 32, 33 (new calibration noises + optimiser seed) N 3,4,5: fid (Euler init) -> {mse, mse+mmd teacher}
# Screening FID-10k (shard 0) for A/B; FID-50k for obj_mse_N3-5, C and D (seed-30 counterparts exist); then score.
C=sit_xl2/controlled
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
TL=01:00:00
sub() {
  name=$1; dep=$2; log=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=$TL -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
design() { name=$1; dep=$2; shift 2; sub d_$name "$dep" $C $C/scripts/design2.py --name $name "$@"; }
gen() { arm=$1; dep=$2; shards=$3; for s in $shards; do j=$(sub g_${arm}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_$arm --cfg 1.5 --shard $s); ALL=$ALL:$j; done; }
ALL=""
for n in 3 4 5 10; do
  TL=01:00:00; j=$(design e_mmdT_N$n "" --n $n --init euler --objective mmd --bank teacher --budget-s 2400); ALL="$ALL${ALL:+:}$j"
  TL=00:20:00; gen e_mmdT_N$n $j "0 1 2 3 4"
done
for n in 5 10; do
  TL=00:40:00; j=$(design dssrel_mmd_N$n "" --family dss --n $n --init dss_released --objective mmd --bank teacher); ALL=$ALL:$j
  TL=00:20:00; gen dssrel_mmd_N$n $j "0 1 2 3 4"
done
TL=01:00:00; S=$(sub score_mmd afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ":" ","
