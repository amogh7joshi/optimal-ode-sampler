#!/bin/bash
# tiger3-vis: remaining read-off evals split over the two L4s (GPU 0 lent by [T3] OCS; GPU 1 ours). Skips finished outputs.
# usage: bash run_eval_split.sh GPU TAG1 TAG2 ...   (TAG = <model>_<method>_N4_<variant>)
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; export CUDA_VISIBLE_DEVICES=$1; shift
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=results/experiments/pixel_gap/readoff
for t in "$@"; do [ -f $R/${t}_50k.json ] || $PY scripts/evaluate.py --model ${t%%_*} --control $R/$t.json --out $R/${t}_50k.json 2>&1 | grep '^{'; done
