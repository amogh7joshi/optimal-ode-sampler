#!/bin/bash
# Submits 10 shards x {guid-fid, guid-dino} (5000 images each, 20 min wall) plus one dependent merge job per preset.
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ids=""
for preset in edm2-img512-s-guid-fid edm2-img512-s-guid-dino; do
  tag=${preset#edm2-img512-}
  shard_ids=""
  for i in 0 1 2 3 4 5 6 7 8 9; do
    log=$X/logs/repro_${tag}_s$i.log
    id=$(sbatch --parsable -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 -t 00:20:00 -J r_${tag}_$i --output=$log --error=$log \
      --wrap="$PY -I $X/scripts/edm2_common.py shard --preset $preset --shard $i --nshards 10 --num-images 50000 --out $X/feats/${tag}_shard$i.npz")
    shard_ids="$shard_ids:$id"; ids="$ids $id"
  done
  feats=$(for i in 0 1 2 3 4 5 6 7 8 9; do printf "$X/feats/${tag}_shard$i.npz "; done)
  log=$X/logs/repro_${tag}_merge.log
  id=$(sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 00:15:00 -J m_${tag} --dependency=afterok$shard_ids --output=$log --error=$log \
    --wrap="$PY -I $X/scripts/edm2_common.py merge --preset $preset --feats $feats")
  ids="$ids $id"
done
echo $ids
