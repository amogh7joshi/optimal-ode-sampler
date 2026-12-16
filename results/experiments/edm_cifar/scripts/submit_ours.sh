#!/bin/bash
# Our OC solver on EDM CIFAR-10: refs -> per (init, NFE) designs mse, mse_mmd (from mse), mmd -> one 50k FID eval job (afterany). Run from anywhere; prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
cd $ROOT
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
INITS=${INITS:-"ddim ddimlsnr dpm2m"}
NFES=${NFES:-"3 4 5 6 8 10"}
W_REFS_CVT=${W_REFS_CVT:-00:21:00}
W_REFS_BANK=${W_REFS_BANK:-00:19:00}
W_MSE=${W_MSE:-00:31:00}
W_MMD=${W_MMD:-00:37:00}
SB="sbatch --parsable -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes"
IDS=""
sub() {
  local log=$E/logs/ours_$1.log
  local id
  id=$($SB --job-name=oc_$1 --time=$2 ${3:+--dependency=$3} --output=$log --error=$log --wrap="cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && $4")
  echo $id
}
eval_wall() {
  # 3 arms x (50 x nfe x 0.38 s gen + 25 s FID) + 60 s startup, x1.3 + 2 min
  echo $(( (3 * (19 * $1 + 25) + 60) * 13 / 600 + 3 ))
}
REFS_CVT=$(sub refs_cvt $W_REFS_CVT "" "$PY $E/scripts/make_refs_edm.py --splits calib,val,test")
REFS_BANK=$(sub refs_bank $W_REFS_BANK "" "$PY $E/scripts/make_refs_edm.py --splits bank")
IDS="$REFS_CVT $REFS_BANK"
D="$PY $E/scripts/design_edm.py"
for init in $INITS; do
  for n in $NFES; do
    A=$(sub ${init}_mse_N$n $W_MSE afterok:$REFS_CVT:$REFS_BANK "$D --name ${init}_mse_N$n --n $n --init $init --objective mse --budget-s 1200")
    B=$(sub ${init}_mse_mmd_N$n $W_MSE afterok:$A "$D --name ${init}_mse_mmd_N$n --n $n --init ctl:${init}_mse_N$n --objective mse_mmd --budget-s 1200")
    C=$(sub ${init}_mmd_N$n $W_MMD afterok:$REFS_CVT:$REFS_BANK "$D --name ${init}_mmd_N$n --n $n --init $init --objective mmd --budget-s 1500")
    V=$(sub eval_${init}_N$n $(eval_wall $n) afterany:$A:$B:$C "$PY $E/scripts/run_arms.py --arms ctl_${init}_mse_N$n:$n,ctl_${init}_mse_mmd_N$n:$n,ctl_${init}_mmd_N$n:$n")
    IDS="$IDS $A $B $C $V"
  done
done
echo $IDS | tee -a $E/ours_jobids.txt
