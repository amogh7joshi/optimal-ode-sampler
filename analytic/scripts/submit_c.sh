#!/bin/bash
# Analytic Phase C: LM / VarPro+Adam / VarPro+LM runs (one method per GPU job, Adam's budget), N4 init sensitivity, merge, 50k generative evals of the main controls. Prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
cd $ROOT
Z=analytic
S=sit_xl2
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4"
SIT_WALL=${SIT_WALL:-00:40:00}; EDM_WALL=${EDM_WALL:-00:36:00}; SIT_STOP=${SIT_STOP:-1980}; EDM_STOP=${EDM_STOP:-2000}
sub() {
  local name=$1 wall=$2 dep=$3; shift 3
  sbatch --parsable -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes --job-name=$name --time=$wall ${dep:+--dependency=$dep} \
    --output=$Z/logs/$name.log --error=$Z/logs/$name.log --wrap="cd $ROOT && $ENVS && $*"
}
run() {
  local model=$1 meth=$2 n=$3 tag=$4; shift 4
  local wall=$SIT_WALL stop=$SIT_STOP
  [ $model = edm ] && wall=$EDM_WALL && stop=$EDM_STOP
  sub c_${model}_${meth}_N${n}${tag} $wall "" "$PY -u $Z/scripts/gn_c.py --model $model --methods $meth --n $n --hard-stop-s $stop --tag '$tag' $*"
}
IDS=""; ALL=""
for meth in lm vpadam vplm; do
  EDMDEP=""
  for n in 3 4 5 10; do
    js=$(run sit $meth $n ""); je=$(run edm $meth $n "")
    IDS="$IDS $js $je"; ALL="$ALL:$js:$je"; EDMDEP="$EDMDEP:$je"
    gw=00:25:00; [ $n = 10 ] && gw=00:28:00
    for s in 0 1 2 3 4; do
      j=$(sub c_g_${meth}_N${n}_$s $gw afterok:$js "$PY -u $S/bench/scripts/gen_arm.py --arm ctl_g1375c4_c_${meth}_N$n --cfg 1.375 --cfg-all-channels --shard $s --adm")
      IDS="$IDS $j"
    done
  done
  j=$(sub c_edm_fid_$meth 00:15:00 afterok${EDMDEP} "$PY -u $E/scripts/run_arms.py --arms ctl_c_${meth}_N3:3,ctl_c_${meth}_N4:4,ctl_c_${meth}_N5:5,ctl_c_${meth}_N10:10")
  IDS="$IDS $j"
  for model in sit edm; do
    for spec in "_s2 --seed 124" "_p1 --perturb-seed 1" "_p2 --perturb-seed 2"; do
      set -- $spec
      j=$(run $model $meth 4 $1 $2 $3); IDS="$IDS $j"; ALL="$ALL:$j"
    done
  done
done
# timing control: VarPro+Adam with TF32 as in the Adam baseline (derivative TF32 off costs ~3x per Adam step, logs/c_check.log); no generative eval
for model in sit edm; do for n in 3 4 5 10; do j=$(run $model vpadam32 $n ""); IDS="$IDS $j"; ALL="$ALL:$j"; done; done
M=$(sbatch --parsable -A fheide --mem=16G --cpus-per-task=2 --time=00:10:00 --job-name=c_merge --dependency=afterany$ALL \
  --output=$Z/logs/c_merge.log --error=$Z/logs/c_merge.log --wrap="cd $ROOT && $PY -u $Z/scripts/c_merge.py")
IDS="$IDS $M"
echo $IDS | tee $Z/jobids_c.txt
