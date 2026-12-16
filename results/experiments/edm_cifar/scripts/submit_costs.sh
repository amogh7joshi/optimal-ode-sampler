#!/bin/bash
# B5: Part 1 controls (F1 xi, F2 full history, F3 dpm3m init, F4 all) and Part 2 running costs (R1 marginal MMD, R2 noise level, R1w = R1 costate-weighted) at N 4, 6 -> 50k FID evals (afterany). Prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
cd $ROOT
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
D="$PY $E/scripts/design_edm.py"
SB="sbatch --parsable -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes"
TABLE=$E/readout/costs_table.md
LAMS="0.01 0.1 1 10"
IDS=""
sub() {
  local log=$E/logs/b5_$1.log
  $SB --job-name=b5_$1 --time=$2 ${3:+--dependency=$3} --output=$log --error=$log --wrap="cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && $4"
}
eval_wall() {
  # k arms x (50 x nfe x 0.38 s gen + 25 s FID) + 60 s startup, x1.3 + 2 min
  echo $(( ($2 * (19 * $1 + 25) + 60) * 13 / 600 + 3 ))
}
base_init() {
  # ours3 init with the lowest raw val objective among ddim/ddimlsnr/dpm2m (existing controls)
  case $1_$2 in 4_mse) echo ddim;; 4_mmd) echo ddimlsnr;; 6_mse) echo ddim;; 6_mmd) echo dpm2m;; esac
}
budget() { [ $1 = mse ] && echo 1200 || echo 1500; }
row() { echo "| $1 | $2 | $3 | $4 | $5 | $6 | |" >> $TABLE; }
cat > $TABLE <<'EOF'
# B5 costs/controls on EDM CIFAR-10 (50k FID, seeds 0-49999, val-selected on the terminal objective)
Baselines (50k): ours3 MSE N4 23.3 N6 8.26; ours3 MMD N4 15.3 N6 3.99; GS N4 4.41 N6 2.55; GAS N4 4.05 N6 2.49.
lam_run chosen once on val per (cost, terminal objective) from {0.01, 0.1, 1, 10} at N4 on ours3 (600 s designs, terminal val objective); R1w reuses the R1 choice.

| control | N | terminal | change vs ours3 | design job | eval job | FID 50k |
|---|---|---|---|---|---|---|
EOF
for n in 4 6; do
  ARMS=""; DEP=""
  for obj in mse mmd; do
    I=$(base_init $n $obj); B=$(budget $obj); W=$([ $obj = mse ] && echo 31 || echo 37)
    for f in f1 f2 f3 f4; do
      case $f in
        f1) X="--init $I --xi"; C="F1 xi, init $I";;
        f2) X="--init $I --family dss"; C="F2 full history, init $I";;
        f3) X="--init dpm3m"; C="F3 dpm3m init";;
        f4) X="--init dpm3m --family dss --xi"; C="F4 = xi + full history + dpm3m";;
      esac
      J=$(sub ${f}_${obj}_N$n $W "" "$D --name ${f}_${obj}_N$n --n $n --objective $obj --budget-s $B $X")
      IDS="$IDS $J"; DEP="$DEP:$J"; ARMS="$ARMS,ctl_${f}_${obj}_N$n:$n"; ROWS="$ROWS|${f}_${obj}_N$n;$n;$obj;$C;$J"
    done
  done
  V=$(sub eval_p1_N$n $(eval_wall $n 8) afterany$DEP "$PY $E/scripts/run_arms.py --arms ${ARMS#,}")
  IDS="$IDS $V"
  echo "$ROWS" | tr '|' '\n' | grep . | while IFS=';' read a b c d e; do row "$a" "$b" "$c" "$d" "$e" "$V"; done
  ROWS=""
done
declare -A SW
for cost in r1 r2; do
  for obj in mse mmd; do
    I=$(base_init 4 $obj)
    SW[${cost}_$obj]=""
    for l in $LAMS; do
      J=$(sub lsw_${cost}_${obj}_l${l}_N4 20 "" "$D --name lsw_${cost}_${obj}_l${l}_N4 --n 4 --init $I --objective $obj --run-cost $cost --lam-run $l --budget-s 600")
      SW[${cost}_$obj]="${SW[${cost}_$obj]}:$J"; IDS="$IDS $J"
    done
  done
done
for n in 4 6; do
  for base in b3 f4; do
    ARMS=""; DEP=""
    for obj in mse mmd; do
      I=$(base_init $n $obj); B=$(budget $obj); W=$([ $obj = mse ] && echo 33 || echo 39)
      [ $base = b3 ] && X="--init $I" || X="--init dpm3m --family dss --xi"
      for cost in r1 r2 r1w; do
        c=${cost%w}; [ $cost = r1w ] && CS="--costate" || CS=""
        SEL=$(for l in $LAMS; do printf "lsw_${c}_${obj}_l${l}_N4,"; done)
        J=$(sub ${base}_${obj}_${cost}_N$n $W afterok${SW[${c}_$obj]} "$D --name ${base}_${obj}_${cost}_N$n --n $n --objective $obj --budget-s $B $X --run-cost $c $CS --lam-run-select ${SEL%,}")
        IDS="$IDS $J"; DEP="$DEP:$J"; ARMS="$ARMS,ctl_${base}_${obj}_${cost}_N$n:$n"; ROWS="$ROWS|${base}_${obj}_${cost}_N$n;$n;$obj;base $base ($X) + $cost;$J"
      done
    done
    V=$(sub eval_p2_${base}_N$n $(eval_wall $n 6) afterany$DEP "$PY $E/scripts/run_arms.py --arms ${ARMS#,}")
    IDS="$IDS $V"
    echo "$ROWS" | tr '|' '\n' | grep . | while IFS=';' read a b c d e; do row "$a" "$b" "$c" "$d" "$e" "$V"; done
    ROWS=""
  done
done
echo $IDS | tee -a $E/b5_jobids.txt
