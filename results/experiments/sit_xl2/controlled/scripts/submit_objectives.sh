#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_objectives.sh ; from the repo root
# Wave A of the terminal-objective study (3-velocity family unless noted), every stage 20 min from the same stage-1 fidelity checkpoint:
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
design() { name=$1; dep=$2; shift 2; sub d_$name "$dep" $C $C/scripts/design2.py --name $name "$@"; }
gen() { arm=$1; dep=$2; shards=$3; for s in $shards; do j=$(sub g_${arm}_$s afterok:$dep $B $B/scripts/gen_arm.py --arm ctl_$arm --cfg 1.5 --shard $s); ALL=$ALL:$j; done; }
TR=$(sub refs_traj "" $C $C/scripts/refs_extra.py --mode traj)
S32=$(sub refs_seed32 "" $C $C/scripts/refs_extra.py --mode seed --seed 32)
S33=$(sub refs_seed33 "" $C $C/scripts/refs_extra.py --mode seed --seed 33)
ALL=$TR:$S32:$S33
for n in 3 4 5 10; do
  full="0"; [ $n -le 5 ] && full="0 1 2 3 4"
  j=$(design obj_mse_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mse); ALL=$ALL:$j; gen obj_mse_N$n $j "$full"
  j=$(design obj_mmdT_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mmd --bank teacher); ALL=$ALL:$j; gen obj_mmdT_N$n $j 0
  j=$(design obj_mmdR_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mmd --bank real); ALL=$ALL:$j; gen obj_mmdR_N$n $j 0
  j=$(design obj_msemmdR_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mse_mmd --bank real --lam 10); ALL=$ALL:$j; gen obj_msemmdR_N$n $j 0
  j=$(design obj_traj_N$n "afterok:$TR" --n $n --init ctl:ours3_N${n}_fid --objective traj); ALL=$ALL:$j; gen obj_traj_N$n $j 0
  j=$(design obj_trajmmdT_N$n "afterok:$TR" --n $n --init ctl:ours3_N${n}_fid --objective traj_mmd --bank teacher --lam 10); ALL=$ALL:$j; gen obj_trajmmdT_N$n $j 0
  for lam in 0.1 1 100; do
    j=$(design lam${lam}_N$n "" --n $n --init ctl:ours3_N${n}_fid --objective mse_mmd --bank teacher --lam $lam); ALL=$ALL:$j; gen lam${lam}_N$n $j 0
  done
done
for n in 5 10; do
  j=$(design dssrel_fid_N$n "" --family dss --n $n --init dss_released --objective mse); ALL=$ALL:$j; gen dssrel_fid_N$n $j "0 1 2 3 4"
  j=$(design dssrel_dist_N$n "" --family dss --n $n --init dss_released --objective mse_mmd --bank teacher --lam 10); ALL=$ALL:$j; gen dssrel_dist_N$n $j "0 1 2 3 4"
done
for sd in 32 33; do
  R=$S32; [ $sd = 33 ] && R=$S33
  for n in 3 4 5; do
    F=$(design s${sd}_fid_N$n "afterok:$R" --n $n --init euler --objective mse --calib refs_calib_seed$sd.pt --seed $sd); ALL=$ALL:$F
    j=$(design s${sd}_mse_N$n "afterok:$F" --n $n --init ctl:s${sd}_fid_N$n --objective mse --calib refs_calib_seed$sd.pt --seed $sd); ALL=$ALL:$j; gen s${sd}_mse_N$n $j "0 1 2 3 4"
    j=$(design s${sd}_dist_N$n "afterok:$F" --n $n --init ctl:s${sd}_fid_N$n --objective mse_mmd --bank teacher --lam 10 --calib refs_calib_seed$sd.pt --seed $sd); ALL=$ALL:$j; gen s${sd}_dist_N$n $j "0 1 2 3 4"
  done
done
S=$(sub score_objectives afterany:$ALL $B $B/scripts/score.py)
echo "$ALL:$S" | tr ':' ','
