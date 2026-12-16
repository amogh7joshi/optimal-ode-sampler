#!/bin/bash
# 2 shards of 25k per (arm, NFE) plus a dependent CPU merge; wall = 1.3 x (25 x (29 + 1.76 NFE) + 14 s) + 2 min from the smoke timing.
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
S=$X/scripts/solvers_edm2.py
ids=""
for arm in euler_poly7 heun_edm_poly7 heun_ds_poly7 ipndm_poly7 dpmpp2m_logsnr dpmpp2m_poly7 dpmpp3m_logsnr dpmpp3m_poly7 unipc3_logsnr unipc3_poly7 gits_ipndm; do
  for nfe in 3 4 5 6 8 10; do
    case $arm:$nfe in heun_edm_poly7:4|heun_edm_poly7:6|heun_edm_poly7:8|heun_edm_poly7:10|heun_ds_poly7:3|heun_ds_poly7:5) continue;; esac
    wall=$(python3 -c "print(int((1.3*(25*(29+1.76*$nfe)+14)+120)/60)+1)")
    dep=""; feats=""
    for i in 0 1; do
      log=$X/logs/${arm}_n${nfe}_s$i.log
      id=$(sbatch --parsable -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4, -t 00:$wall:00 -J ${arm}_$nfe --output=$log --error=$log \
        --wrap="$PY -I $S shard --arm $arm --nfe $nfe --shard $i --nshards 2 --out $X/feats/${arm}_n${nfe}_s$i.npz")
      dep="$dep:$id"; ids="$ids $id"; feats="$feats $X/feats/${arm}_n${nfe}_s$i.npz"
    done
    log=$X/logs/${arm}_n${nfe}_merge.log
    id=$(sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 00:15:00 -J m_${arm}_$nfe --dependency=afterok$dep --output=$log --error=$log \
      --wrap="$PY -I $S merge --arm $arm --nfe $nfe --feats $feats")
    ids="$ids $id"
  done
done
echo $ids
