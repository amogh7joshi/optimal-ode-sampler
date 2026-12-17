#!/bin/bash
# Directive G STEP 0 (one job per cell: the 3 seeds' relaxed-init reproduction check, FID-10k both) and STEP 1 (one price job
# per control, afterok its cell's STEP 0 job: step0.py exits 3 unless bit-exact). Run from the worktree root; outputs in the
# main checkout. Prints "name jobid" lines.
set -e
W=$(pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; O=$M/results/experiments/relaxed_guidance
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; E=results/experiments/relaxed_guidance
mkdir -p $O/logs $O/controls $O/step0 $O/prices
src() { [ $1 = sit ] && echo $M/results/experiments/cfg_ablation/controls/g1.375_N$2_mmd_free_s$3.json || echo $M/results/experiments/endpoint/controls/edm2_N$2_s$3_A1.json; }
sub() { sbatch --parsable -A fheide -J "$1" -t "$2" --cpus-per-task=8 --mem=$3 --gres=gpu:1 --output=$O/logs/$1.log --error=$O/logs/$1.log ${4:+--dependency=afterok:$4 --kill-on-invalid-dep=yes} --wrap "set -e; cd $W; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $5"; }
for model in sit edm2; do for n in 4 6; do
  cmd=""
  for s in 123 124 125; do
    name=${model}_${n}steps_mmd_s2_freeendpoint_relaxedguidanceinit_seed$s
    cmd="$cmd $PY $E/step0.py --model $model --control $(src $model $n $s) --relaxed-out $O/controls/$name.json --out $O/step0/$name.json;"
  done
  [ $model = sit ] && wall=45 || wall=55
  j0=$(sub g_step0_${model}_N$n $wall 16G "" "$cmd"); echo "g_step0_${model}_N$n $j0"
  for s in 123 124 125; do
    name=${model}_${n}steps_mmd_s2_freeendpoint_seed${s}_relaxedguidanceprice
    [ $model = sit ] && wall=40 || wall=75
    j=$(sub g_price_${model}_N${n}_s$s $wall 16G $j0 "$PY $E/price.py --model $model --control $(src $model $n $s) --out $O/prices/$name.json"); echo "g_price_${model}_N${n}_s$s $j"
  done
done; done
