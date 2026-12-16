#!/bin/bash
# usage: bash flowdcn/scripts/submit_ours.sh [refs dep a:b:c] ; from the repo root
# Our design on FlowDCN, single stage from Euler, equal budget: fdcn_mse_N* (MSE-only), fdcn_mmd_N* (MMD-only), fdcn_mmdxi_N* (MMD-only + xi); NFE 3,4,5,6,8,10.
# Then 50k ADM evals (gen_arm_fdcn --arm ctl_<name> --adm), 2 shards per job at NFE<=8 (walls from Euler shards: 9.1/9.9/10.7/11.5/13.5/15.4 min at N3/4/5/6/8/10).
F=flowdcn
S=sit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
REFS=$1
DWALL=${DWALL:-00:36:00}
BUDGET=${BUDGET:-1440}
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$S/scripts:$S/bench/scripts:$S/protocol_audit/scripts"
sub() {
  name=$1; tl=$2; dep=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=afterok:$dep"
  sbatch --parsable $depflag --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $*"
}
G="$PY -u $F/scripts/gen_arm_fdcn.py --adm"
declare -A PAIR=([3]=00:26:00 [4]=00:28:00 [5]=00:30:00 [6]=00:32:00 [8]=00:37:00)
declare -A ONE=([3]=00:14:00 [4]=00:15:00 [5]=00:16:00 [6]=00:17:00 [8]=00:20:00 [10]=00:22:00)
IDS=""
for n in 3 4 5 6 8 10; do
  for v in mse mmd mmdxi; do
    name=fdcn_${v}_N$n; obj=${v%xi}; xi=""; [ $v = mmdxi ] && xi="--xi"
    d=$(sub d_$name $DWALL "$REFS" $PY -u $F/scripts/design_fdcn.py --name $name --n $n --objective $obj $xi --budget-s $BUDGET) || { echo "REFUSED at design $name; ids so far: $IDS"; exit 1; }
    IDS="$IDS $d"
    if [ $n -le 8 ]; then
      for p in "0 1" "2 3"; do set -- $p
        j=$(sub g_${name}_$1$2 ${PAIR[$n]} $d "$G --arm ctl_$name --shard $1 && $G --arm ctl_$name --shard $2") || { echo "REFUSED at eval $name; ids so far: $IDS"; exit 1; }; IDS="$IDS $j"
      done
      shards=4
    else
      shards="0 1 2 3 4"
    fi
    for s in $shards; do j=$(sub g_${name}_$s ${ONE[$n]} $d "$G --arm ctl_$name --shard $s") || { echo "REFUSED at eval $name; ids so far: $IDS"; exit 1; }; IDS="$IDS $j"; done
  done
done
echo "ids$IDS"
