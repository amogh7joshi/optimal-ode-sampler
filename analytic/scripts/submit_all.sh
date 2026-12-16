#!/bin/bash
# Analytic Phase A: EDM + SiT final-step analyses, merge/plots, and 50k evals of the LS-final-row controls. Prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
cd $ROOT
Z=analytic
S=sit_xl2
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
sub() {
  local name=$1 wall=$2 dep=$3 log=$4; shift 4
  sbatch --parsable -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes --job-name=$name --time=$wall ${dep:+--dependency=$dep} \
    --output=$log --error=$log --wrap="cd $ROOT && $ENVS && $*"
}
A1=$(sub an_edm 00:06:00 "" $Z/logs/an_edm.log "$PY -u $Z/scripts/ls_edm.py")
A2=$(sub an_sit_a 00:22:00 "" $Z/logs/an_sit_a.log "SIT_GUIDANCE=g1375c4 $PY -u $Z/scripts/ls_sit.py --ns 3,4,5 --tag _a")
A3=$(sub an_sit_b 00:20:00 "" $Z/logs/an_sit_b.log "SIT_GUIDANCE=g1375c4 $PY -u $Z/scripts/ls_sit.py --ns 10 --tag _b")
M=$(sbatch --parsable -A fheide --mem=16G --cpus-per-task=2 --time=00:05:00 --kill-on-invalid-dep=yes --job-name=an_merge --dependency=afterok:$A1:$A2:$A3 \
  --output=$Z/logs/an_merge.log --error=$Z/logs/an_merge.log --wrap="cd $ROOT && $PY -u $Z/scripts/merge_plot.py")
V=$(sub an_edm_fid 00:15:00 afterok:$A1 $Z/logs/an_edm_fid.log "$PY -u $E/scripts/run_arms.py --arms ctl_s_mse_ls_N3:3,ctl_s_mse_ls_N4:4,ctl_s_mse_ls_N5:5,ctl_s_mse_ls_N10:10")
IDS="$A1 $A2 $A3 $M $V"
for n in 3 4 5 10; do
  dep=$A2; wall=00:25:00
  [ $n = 10 ] && dep=$A3 && wall=00:28:00
  for s in 0 1 2 3 4; do
    j=$(sub an_g_ls_N${n}_$s $wall afterok:$dep $Z/logs/g_ls_N${n}_$s.log "$PY -u $S/bench/scripts/gen_arm.py --arm ctl_g1375c4_s_mse_ls_N$n --cfg 1.375 --cfg-all-channels --shard $s --adm")
    IDS="$IDS $j"
  done
done
echo $IDS | tee $Z/jobids.txt
