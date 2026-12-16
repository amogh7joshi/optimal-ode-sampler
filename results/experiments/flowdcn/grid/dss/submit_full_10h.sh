#!/bin/bash
# usage: bash flowdcn/grid/dss/submit_full_10h.sh ; from the repo root. FlowDCN DSS official recipe N3-6, budget raised so 1565 iters fit (19.4 s/it at N6 -> 8.4 h): --budget-s 36000, wall 11 h; resumes from --ckpt.
R=.
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4 PYTHONPATH=$R/sit_xl2/scripts:$R/sit_xl2/bench/scripts"
SB="-A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1"
D=$R/flowdcn/grid/dss
sub() { local name=$1 wall=$2 dep=$3; shift 3
  local depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$wall $SB --wrap="$ENVS && $*"; }
for n in 3 4 5 6; do
  name=dssgrid_fdcn_N$n
  t=$(sub $name 11:00:00 "" "DSS_MODEL=flowdcn $PY -I -u $D/scripts/dss_grid.py --n $n --name $name --ckpt $D/ckpt/$name.pt --budget-s 36000 --max-iters 1565")
  echo "train $name $t wall 11:00:00 budget 36000s max_iters 1565 (resubmitted: 20400 s budget would stop at ~1050 iters)" >> $D/jobs.txt
  ids=""
  for s in 0 1 2 3 4; do
    id=$(sub gen_${name}_$s 00:28:00 afterok:$t "$PY -u $R/flowdcn/scripts/gen_arm_fdcn.py --arm ctl_$name --shard $s --adm"); ids="$ids:$id"
  done
  echo "gen $name ${ids#:} wall 00:28:00" >> $D/jobs.txt
  sj=$(sub score_$name 00:40:00 afterany$ids "$PY -u $D/scripts/score_fdcn_grid.py ${name}_")
  echo "score $name $sj wall 00:40:00" >> $D/jobs.txt
  echo "N$n train $t gen ${ids#:} score $sj"
done
