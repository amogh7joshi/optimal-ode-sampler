#!/bin/bash
# merges every (arm, NFE) whose two shard files exist and that has no row yet in results.jsonl
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
for arm in euler_poly7 heun_edm_poly7 heun_ds_poly7 ipndm_poly7 dpmpp2m_logsnr dpmpp2m_poly7 dpmpp3m_logsnr dpmpp3m_poly7 unipc3_logsnr unipc3_poly7 gits_ipndm; do
  for nfe in 3 4 5 6 8 10; do
    f0=$X/feats/${arm}_n${nfe}_s0.npz; f1=$X/feats/${arm}_n${nfe}_s1.npz
    [ -f $f0 ] && [ -f $f1 ] || continue
    grep -q "\"method\": \"$arm\", \"nfe\": $nfe," $X/results.jsonl 2>/dev/null && continue
    $PY -I $X/scripts/solvers_edm2.py merge --arm $arm --nfe $nfe --feats $f0 $f1
  done
done
