#!/bin/bash
# trains DSS / LD3 / AMED for budgets A and B, then 2 shard evals + a merge per (method, budget, NFE); walls from smoke timing (cap-based training)
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
S=$X/scripts/learned_edm2.py
ALL=""
sb() { # name wall dep cmd
  local log=$X/logs/$1.log
  local d=""; [ -n "$3" ] && d="--dependency=afterok:$3"
  sbatch --parsable -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 --exclude=tiger-g06c1g4, -t 00:$2:00 -J $1 $d --output=$log --error=$log --wrap="$4"
}
declare -A TRAIN
# DSS A: shared 4-student run, official sample count (50k trajectories = 3125 iters at batch 16), chained resumable jobs
prev=""
for k in $(seq 1 12); do
  id=$(sb dss_A_c$k 40 "$prev" "$PY -I $S dss --budget A --ns 3 4 5 6 --iters 3125 --cap-s 1650 --state $X/learned/dss_A_state.pt"); prev=$id; ALL="$ALL $id"
done
for n in 3 4 5 6; do TRAIN[dss_A_$n]=$prev; done
for n in 3 4 5 6; do
  id=$(sb dss_B_N$n 37 "" "$PY -I $S dss --budget B --ns $n --iters 100000 --cap-s 1500 --state $X/learned/dss_B_N${n}_state.pt"); TRAIN[dss_B_$n]=$id; ALL="$ALL $id"
done
# LD3 A: two N per job, official recipe (50 train + 50 valid, 2+3 rounds); B: 100+100 within a 25 min cap
for pair in "3 4" "5 6"; do
  set -- $pair
  id=$(sb ld3_A_N$1$2 35 "" "$PY -I $S ld3 --budget A --nfe $1 --cap-s 700 && $PY -I $S ld3 --budget A --nfe $2 --cap-s 700"); TRAIN[ld3_A_$1]=$id; TRAIN[ld3_A_$2]=$id; ALL="$ALL $id"
done
for n in 3 4 5 6; do
  id=$(sb ld3_B_N$n 37 "" "$PY -I $S ld3 --budget B --nfe $n --cap-s 1500"); TRAIN[ld3_B_$n]=$id; ALL="$ALL $id"
done
# AMED: NFE 3,5 with AFS (official), NFE 4,6 without; A = 10k trajectories, B = 25 min cap
id=$(sb amed_A_35 32 "" "$PY -I $S amed --budget A --nfe 3 --afs 1 --kimg 10 --cap-s 600 && $PY -I $S amed --budget A --nfe 5 --afs 1 --kimg 10 --cap-s 600"); TRAIN[amed_A_3]=$id; TRAIN[amed_A_5]=$id; ALL="$ALL $id"
id=$(sb amed_A_46 32 "" "$PY -I $S amed --budget A --nfe 4 --afs 0 --kimg 10 --cap-s 600 && $PY -I $S amed --budget A --nfe 6 --afs 0 --kimg 10 --cap-s 600"); TRAIN[amed_A_4]=$id; TRAIN[amed_A_6]=$id; ALL="$ALL $id"
for n in 3 4 5 6; do
  afs=$([ $((n % 2)) = 1 ] && echo 1 || echo 0)
  id=$(sb amed_B_N$n 37 "" "$PY -I $S amed --budget B --nfe $n --afs $afs --kimg 1000 --cap-s 1500"); TRAIN[amed_B_$n]=$id; ALL="$ALL $id"
done
# evals
for m in dss ld3 amed; do for b in A B; do for n in 3 4 5 6; do
  wall=$(python3 -c "print(int((1.3*(25*(29+1.76*$n)+14)+120)/60)+1)")
  dep=""; feats=""; ids=""
  for i in 0 1; do
    id=$(sb ev_${m}_${b}_N${n}_s$i $wall "${TRAIN[${m}_${b}_$n]}" "$PY -I $S shard --method $m --budget $b --nfe $n --shard $i --nshards 2 --out $X/feats/${m}_${b}_N${n}_s$i.npz"); ids="$ids:$id"; ALL="$ALL $id"
    feats="$feats $X/feats/${m}_${b}_N${n}_s$i.npz"
  done
  log=$X/logs/m_${m}_${b}_N${n}.log
  id=$(sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 00:15:00 -J m_${m}_${b}_$n --dependency=afterok$ids --output=$log --error=$log --wrap="$PY -I $S merge --method $m --budget $b --nfe $n --feats $feats"); ALL="$ALL $id"
done; done; done
echo $ALL
