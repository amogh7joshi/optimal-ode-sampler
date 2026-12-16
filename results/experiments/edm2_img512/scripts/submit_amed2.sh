#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
S=$X/scripts/learned_edm2.py
ALL=""
sb() { local log=$X/logs/$1.log; local d=""; [ -n "$3" ] && d="--dependency=afterok:$3"
  sbatch --parsable -A fheide --gres=gpu:1 --mem=48G --cpus-per-task=8 --exclude=tiger-g06c1g4, -t 00:$2:00 -J $1 $d --output=$log --error=$log --wrap="$4"; }
for b in A B; do for n in 3 4 5 6; do
  afs=$((n % 2))
  if [ $b = A ]; then kimg=20; cap=2000; w=38; else kimg=1000; cap=1500; w=30; fi
  tr=$(sb amed2_${b}_N$n $w "" "$PY -I $S amed --budget $b --nfe $n --afs $afs --kimg $kimg --cap-s $cap"); ALL="$ALL $tr"
  wall=$(python3 -c "print(int((1.3*(25*(29+1.76*$n)+14)+120)/60)+1)")
  feats=""; ids=""
  for i in 0 1; do
    id=$(sb ev_amed2_${b}_N${n}_s$i $wall "$tr" "$PY -I $S shard --method amed2 --budget $b --nfe $n --shard $i --nshards 2 --out $X/feats/amed2_${b}_N${n}_s$i.npz"); ids="$ids:$id"; ALL="$ALL $id"
    feats="$feats $X/feats/amed2_${b}_N${n}_s$i.npz"
  done
  log=$X/logs/m_amed2_${b}_N${n}.log
  id=$(sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 00:15:00 -J m_amed2_${b}_$n --dependency=afterok$ids --output=$log --error=$log --wrap="$PY -I $S merge --method amed2 --budget $b --nfe $n --feats $feats"); ALL="$ALL $id"
done; done
echo $ALL
