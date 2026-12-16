#!/bin/bash
# usage: bash flowdcn/scripts/submit_classical.sh ; from the repo root
# gate: euler_N250 cfg 1.375 (official Euler-ODE-250, FlowDCN README 2.01) as 50 sub-shards of 1000 images (0.7 s per NFE per 125 images on H100 => 37 min each)
# grid: euler_N{3,4,5,6,8,10} cfg 1.375, 5 shards of 10k, wall = 1.3 x (820 + 56 N) s + 2 min
F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; tl=$2; shift 2
  sbatch --parsable --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts && $PY -u $F/scripts/gen_arm_fdcn.py $*"
}
GATE=""; GRID=""
for s in $(seq 0 49); do GATE="$GATE $(sub gate_e250_$s 00:37:00 --arm euler_N250 --shard $s --shard-size 1000 --adm)"; done
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
for n in 3 4 5 6 8 10; do for s in 0 1 2 3 4; do GRID="$GRID $(sub fdcn_euler_N${n}_$s ${TL[$n]} --arm euler_N$n --shard $s --adm)"; done; done
echo "GATE:$GATE"; echo "GRID:$GRID"
