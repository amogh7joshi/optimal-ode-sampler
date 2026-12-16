# Gate (released FlowDCN-B solvers on XL) + deviation ladder at N10 + official-recipe rerun N3/4/5/6/8/10; every arm FID-50k on FlowDCN-XL through gen_arm_fdcn + score_fdcn.
F=flowdcn
D=$F/dss_debug
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts"
SB="-A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1"
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
J=$D/jobs.txt
GENS=""
gens() { local name=$1 n=$2 dep=$3 ids=""
  for s in 0 1 2 3 4; do en=fdcn_${name}_$s
    id=$(sbatch --parsable $dep --job-name=$en --output=$D/logs/$en.log --error=$D/logs/$en.log --time=${TL[$n]} $SB --wrap="$ENVS && $PY -u $F/scripts/gen_arm_fdcn.py --arm ctl_$name --shard $s --adm")
    ids="$ids:$id"; done
  GENS="$GENS$ids"; echo "gen $name ${ids#:} wall ${TL[$n]}" >> $J; }
search() { local name=$1 n=$2 wall=$3; shift 3
  id=$(sbatch --parsable --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$wall $SB --wrap="$ENVS && $PY -I -u $D/scripts/dss_fix_search.py --n $n --name $name --ckpt $D/ckpt/$name.pt $*")
  echo "search $name $id wall $wall args: $*" >> $J
  gens $name $n "--dependency=afterok:$id"; }
for n in 5 6 8 10; do gens dss_fix_released_N$n $n ""; done
GATE=$GENS
sg=$(sbatch --parsable --dependency=afterany$GATE --job-name=fdcn_dss_fix_score_gate --output=$D/logs/score_gate.log --error=$D/logs/score_gate.log --time=00:40:00 $SB --wrap="$ENVS && $PY -u $F/scripts/score_fdcn.py")
echo "score_gate $sg wall 00:40:00" >> $J
search dss_fix_teacherB_N10 10 08:00:00 --net b --dt-param raw --no-final-huber --batch 4 --accum 1 --max-iters 12500
search dss_fix_softmax_N10 10 08:00:00 --net b --dt-param softmax --no-final-huber --batch 4 --accum 1 --max-iters 12500
search dss_fix_batch32_N10 10 08:00:00 --net b --dt-param softmax --no-final-huber --batch 4 --accum 8 --max-iters 1565
for n in 3 4 5 6 8 10; do search dss_fix_official_N$n $n 08:00:00 --net b --dt-param softmax --final-huber --batch 4 --accum 8 --max-iters 1565; done
search dss_fix_officialxl_N10 10 14:00:00 --net xl --dt-param softmax --final-huber --batch 4 --accum 8 --max-iters 1565
sf=$(sbatch --parsable --dependency=afterany$GENS:$sg --job-name=fdcn_dss_fix_score_all --output=$D/logs/score_all.log --error=$D/logs/score_all.log --time=00:40:00 $SB --wrap="$ENVS && $PY -u $F/scripts/score_fdcn.py")
echo "score_all $sf wall 00:40:00" >> $J
cat $J
