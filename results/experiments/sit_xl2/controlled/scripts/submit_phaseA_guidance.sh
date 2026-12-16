#!/bin/bash
# usage: bash sit_xl2/controlled/scripts/submit_phaseA_guidance.sh ; from the repo root
# Phase A: refs (g1375c4, nocfg) -> designs (mse; mse_mmd from mse; mmd from euler) -> 50k ADM evals; plus dss5..10 under all configs and old g15c3 controls.
# Names: <tag>_{mse,msemmd,mmd}_N<n>; files per guidance: refs_calib_<tag>.pt, refs_val_<tag>.pt (controlled/), refs_test_<tag>.pt (sit_xl2/), distribution/bank_<tag>.pt.
C=sit_xl2/controlled
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
TL=00:40:00
GUID=g15c3
sub() {
  name=$1; dep=$2; log=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$log/logs/$name.log --error=$log/logs/$name.log --time=$TL -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export SIT_GUIDANCE=$GUID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
flags() { case $1 in g1375c4) echo "--cfg 1.375 --cfg-all-channels";; g15c3) echo "--cfg 1.5";; nocfg) echo "--cfg 1.0 --cfg-all-channels";; esac; }
design() { name=$1; dep=$2; shift 2; sub d_$name "$dep" $C $C/scripts/design2.py --name $name "$@"; }
gen() { arm=$1; dep=$2; for s in 0 1 2 3 4; do j=$(sub g_${GUID}_${arm}_$s "$dep" $B $B/scripts/gen_arm.py --arm $arm $(flags $GUID) --shard $s --adm); echo -n "$j "; done; }
ALL=""
for GUID in g1375c4 nocfg; do
  R=""
  for p in calib val test bank; do j=$(sub refs_${GUID}_$p "" $C $C/scripts/refs_guid.py --part $p); R="$R${R:+:}$j"; done
  DEP="afterok:$R"
  for n in 3 4 5 6 8 10; do
    t=${GUID}_mse_N$n; j1=$(design $t "$DEP" --n $n --init euler --objective mse --bank teacher --budget-s 1200)
    t2=${GUID}_msemmd_N$n; j2=$(design $t2 "afterok:$j1:$R" --n $n --init ctl:$t --objective mse_mmd --bank teacher --budget-s 1200)
    t3=${GUID}_mmd_N$n; j3=$(design $t3 "$DEP" --n $n --init euler --objective mmd --bank teacher --budget-s 1800)
    ALL="$ALL $j1 $j2 $j3 $(gen ctl_$t afterok:$j1) $(gen ctl_$t2 afterok:$j2) $(gen ctl_$t3 afterok:$j3)"
  done
done
GUID=g15c3
for n in 6 8; do
  t=g15c3_mse_N$n; j1=$(design $t "" --n $n --init euler --objective mse --bank teacher --budget-s 1200)
  t2=g15c3_msemmd_N$n; j2=$(design $t2 "afterok:$j1" --n $n --init ctl:$t --objective mse_mmd --bank teacher --budget-s 1200)
  t3=g15c3_mmd_N$n; j3=$(design $t3 "" --n $n --init euler --objective mmd --bank teacher --budget-s 1800)
  ALL="$ALL $j1 $j2 $j3 $(gen ctl_$t afterok:$j1) $(gen ctl_$t2 afterok:$j2) $(gen ctl_$t3 afterok:$j3)"
done
for n in 3 4 5 10; do
  for a in ours3_N${n}_fid ours3_N${n}_dist e_mmdT_N$n; do ALL="$ALL $(gen ctl_$a '')"; done
done
for GUID in g15c3 g1375c4 nocfg; do for n in 5 6 7 8 9 10; do ALL="$ALL $(gen dss$n '')"; done; done
echo $ALL
