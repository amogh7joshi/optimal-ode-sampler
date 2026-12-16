#!/bin/bash
# usage: bash flowdcn/scripts/submit_ours_refs.sh ; from the repo root
# FlowDCN refs for our design (calib/val/test dopri5 1e-5, teacher bank in 2 halves), then the <=10 min sanity (C=0 == euler, 150 s MMD+xi design lowers val MMD); prints job ids.
F=flowdcn
S=sit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$S/scripts:$S/bench/scripts:$S/protocol_audit/scripts"
sub() {
  name=$1; tl=$2; dep=$3; shift 3
  depflag=""; [ -n "$dep" ] && depflag="--dependency=afterok:$dep"
  sbatch --parsable $depflag --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $*"
}
mkdir -p $F/controlled/controls
R=$(sub fdcn_refs_calib 00:30:00 "" $PY -u $F/scripts/refs_fdcn.py --part calib)
R=$R:$(sub fdcn_refs_val 00:15:00 "" $PY -u $F/scripts/refs_fdcn.py --part val)
R=$R:$(sub fdcn_refs_test 00:30:00 "" $PY -u $F/scripts/refs_fdcn.py --part test)
R=$R:$(sub fdcn_refs_bank0 00:30:00 "" $PY -u $F/scripts/refs_fdcn.py --part bank --half 0)
R=$R:$(sub fdcn_refs_bank1 00:30:00 "" $PY -u $F/scripts/refs_fdcn.py --part bank --half 1)
echo "refs ${R//:/ }"
