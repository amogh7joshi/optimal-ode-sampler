#!/bin/bash
# usage: bash flowdcn/scripts/submit_learned.sh ; from the repo root
# DSS search (6 jobs, one per NFE), BezierFlow training (2 packed jobs), then 50k ADM evals (5 shards x 12 controls) afterok the producing job; prints all job ids.
F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts"
sub() {
  name=$1; tl=$2; dep=$3; shift 3
  d=""; [ -n "$dep" ] && d="--dependency=afterok:$dep"
  sbatch --parsable $d --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $PY -u $*"
}
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
ids=""
ev() {  # name producer_job_id
  for s in 0 1 2 3 4; do j=$(sub fdcn_$1_$s ${TL[$3]} $2 $F/scripts/gen_arm_fdcn.py --arm ctl_$1 --shard $s --adm); ids="$ids $j"; done
}
for n in 3 4 5 6 8 10; do
  j=$(sub fdcn_dss_search_N$n 00:38:00 "" $F/scripts/dss_search.py --n $n --name dss_fdcn_N$n); ids="$ids $j"; ev dss_fdcn_N$n $j $n
done
g=$(sub fdcn_bez_gen 00:25:00 "" $F/scripts/bez_train.py --gen-only); ids="$ids $g"
j=$(sub fdcn_bez_train_a 00:30:00 $g $F/scripts/bez_train.py --ns 3 4 5 --tag bez_fdcn); ids="$ids $j"; for n in 3 4 5; do ev bez_fdcn_N$n $j $n; done
j=$(sub fdcn_bez_train_b 00:30:00 $g $F/scripts/bez_train.py --ns 6 8 10 --tag bez_fdcn); ids="$ids $j"; for n in 6 8 10; do ev bez_fdcn_N$n $j $n; done
echo $ids
