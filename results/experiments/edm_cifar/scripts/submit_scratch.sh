#!/bin/bash
# Equal-budget, no warm start: mse, mse_mmd (joint, lam 10) and mmd, each optimised from DDIM (EDM rho-7 grid) for 1500 s, NFE 3-10; 50k FID. Names s_<obj>_N<n>. Prints job ids.
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
cd $ROOT
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
SB="sbatch --parsable -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes"
sub() {
  local log=$E/logs/scratch_$1.log
  $SB --job-name=oc_$1 --time=$2 ${3:+--dependency=$3} --output=$log --error=$log --wrap="cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && $4"
}
eval_wall() { echo $(( (3 * (19 * $1 + 25) + 60) * 13 / 600 + 3 )); }
for n in 3 4 5 6 8 10; do
  D=""
  for obj in mse mse_mmd mmd; do
    j=$(sub s_${obj}_N$n 00:37:00 "" "$PY $E/scripts/design_edm.py --name s_${obj}_N$n --n $n --init ddim --objective $obj --budget-s 1500")
    D="$D:$j"; echo -n "$j "
  done
  echo -n "$(sub eval_s_N$n $(eval_wall $n) afterany$D "$PY $E/scripts/run_arms.py --arms ctl_s_mse_N$n:$n,ctl_s_mse_mmd_N$n:$n,ctl_s_mmd_N$n:$n") "
done
echo
