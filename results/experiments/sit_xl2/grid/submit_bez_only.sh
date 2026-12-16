#!/bin/bash
# usage: bash sit_xl2/grid/submit_grid.sh ; from the repo root. DSS (SiT, FlowDCN) + BezierFlow (SiT), N3-6, 1 seed; no deadline.
R=.
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4 PYTHONPATH=$R/sit_xl2/scripts:$R/sit_xl2/bench/scripts"
SB="-A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1"
sub() { local name=$1 dir=$2 wall=$3 dl=$4 dep=$5; shift 5
  local depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$dir/logs/$name.log --error=$dir/logs/$name.log --time=$wall $SB --wrap="$ENVS && $*"; }
J() { echo "$2" >> $1/jobs.txt; }
# BezierFlow on SiT
D=$R/sit_xl2/grid/bezierflow; mkdir -p $D/logs $D/data
bg=""

bgate=$(sub bezgrid_gate $D 00:15:00 "" "${bg:+afterok:$bg}" "$PY -I -u $D/scripts/bez_train_sit.py --ns 3 4 5 6 --gate --no-control --tag gate_bezgrid_sit")
J $D "gate $bgate wall 00:15:00 (init converted affine vs official sampler and vs Euler-N, N3-6)"
for n in 3 4 5 6; do
  name=bezgrid_sit_N$n
  t=$(sub bezgrid_train_N$n $D 00:40:00 "" afterok:$bgate "$PY -I -u $D/scripts/bez_train_sit.py --ns $n --tag bezgrid_sit")
  J $D "train $name $t wall 00:40:00 (official: 5 rounds x 25 iters, batch 2, LPIPS, 50 train / 50 valid RK45 samples)"
  ids=""
  for s in 0 1 2 3 4; do
    id=$(sub gen_${name}_$s $D 00:20:00 "" afterok:$t "$PY -u $D/scripts/gen_arm_bez_sit.py --arm ctl_$name --shard $s"); ids="$ids:$id"
  done
  J $D "gen $name ${ids#:} wall 00:20:00"
  sj=$(sub score_$name $D 00:40:00 "" afterany$ids "$PY -u $D/scripts/score_sit_grid.py ${name}_")
  J $D "score $name $sj wall 00:40:00"
done
echo done
