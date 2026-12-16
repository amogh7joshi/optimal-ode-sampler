#!/bin/bash
# <=10 min check: rates, Heun-79 pipeline on 500 imgs, refs/design/merge path on tiny data, GAS+AMED cell on 100 imgs
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
A=.; F=$A/edm_ffhq_afhq; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L | head -1
for d in ffhq afhqv2; do
  export DS=$d; rm -rf /tmp/sm_$d; 
  $PY $F/scripts/shard_gen.py --stats /tmp/sm_$d --units "euler:10@0+500,edm_heun:79@0+250"
  $PY $F/scripts/merge_fid.py --stats /tmp/sm_$d --results /tmp/sm_$d.jsonl --expect-n 500
done
export DS=ffhq
$PY $F/scripts/refs64.py --split calib --n 16 --steps 20 --out-dir /tmp/sm_refs && $PY $F/scripts/refs64.py --split val --n 16 --steps 20 --out-dir /tmp/sm_refs && $PY $F/scripts/refs64.py --split test --n 16 --steps 20 --out-dir /tmp/sm_refs && $PY $F/scripts/refs64.py --split bank --n 16 --steps 20 --out-dir /tmp/sm_refs
timeout 200 $PY $F/scripts/design64.py --name smk --n 4 --init ddim --objective mmd --budget-s 45 --refs-dir /tmp/sm_refs --out-dir /tmp/sm_ctl
export N=100 RES=/tmp/sm_cells.jsonl
for d in ffhq afhqv2; do DS=$d; source $F/scripts/f_lib.sh; gas_cell GAS 4; done
DS=ffhq; source $F/scripts/f_lib.sh; amed_cell 00008-ffhq-3-3-amed-dpm-1-uni1.0-afs 3 AMED-Solver
cat /tmp/sm_cells.jsonl | cut -c1-120
