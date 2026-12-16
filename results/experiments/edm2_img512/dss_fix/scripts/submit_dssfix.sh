#!/bin/bash
# DSS with softmax timedeltas: budget A (chained resumable, shared 4-student run) and B (per-N 25 GPU-min), then 2 eval shards + merge per (budget, N)
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
S=$X/scripts/learned_edm2.py
L=$X/dss_fix/logs
CHECK=${1:-}
ALL="$CHECK"
sb() { # name wall dep cmd
  local d=""; [ -n "$3" ] && d="--dependency=afterok:$3"
  sbatch --parsable -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 --exclude=tiger-g06c1g4, -t 00:$2:00 -J $1 $d --output=$L/$1.log --error=$L/$1.log --wrap="$4"
}
declare -A TRAIN
prev="$CHECK"
for k in $(seq 1 12); do
  id=$(sb dssfix_A_c$k 40 "$prev" "$PY -I $S dss --dt-param softmax --budget A --ns 3 4 5 6 --iters 3125 --cap-s 1650 --state $X/learned/dssfix_A_state.pt"); prev=$id; ALL="$ALL $id"
done
for n in 3 4 5 6; do TRAIN[A_$n]=$prev; done
for n in 3 4 5 6; do
  id=$(sb dssfix_B_N$n 37 "$CHECK" "$PY -I $S dss --dt-param softmax --budget B --ns $n --iters 100000 --cap-s 1500 --state $X/learned/dssfix_B_N${n}_state.pt"); TRAIN[B_$n]=$id; ALL="$ALL $id"
done
for b in A B; do for n in 3 4 5 6; do
  wall=$(python3 -c "print(int((1.3*(25*(29+1.76*$n)+14)+120)/60)+1)")
  feats=""; ids=""
  for i in 0 1; do
    id=$(sb ev_dssfix_${b}_N${n}_s$i $wall "${TRAIN[${b}_$n]}" "$PY -I $S shard --method dssfix --budget $b --nfe $n --shard $i --nshards 2 --out $X/feats/dssfix_${b}_N${n}_s$i.npz"); ids="$ids:$id"; ALL="$ALL $id"
    feats="$feats $X/feats/dssfix_${b}_N${n}_s$i.npz"
  done
  lg=$L/m_dssfix_${b}_N${n}.log
  id=$(sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 01:05:00 -J m_dssfix_${b}_$n --dependency=afterok$ids --output=$lg --error=$lg --wrap="$PY -I $S merge --method dssfix --budget $b --nfe $n --feats $feats"); ALL="$ALL $id"
done; done
echo $ALL
