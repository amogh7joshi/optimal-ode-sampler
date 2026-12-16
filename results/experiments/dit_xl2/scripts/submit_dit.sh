#!/bin/bash
# usage: bash dit_xl2/scripts/submit_dit.sh gate|grid|fix ; fix = x0-predict solvers rerun without the x0 thresholding under tag suffix _nothr, plus a dependent CPU scoring job; from the repo root. Walls via env GATE_WALL / GRID_WALL (HH:MM:SS).
D=dit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; wall=$2; shift 2
  sbatch --parsable --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$wall -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $*"
}
ids=""
if [ "$1" = gate ]; then
  for s in $(seq 0 $((GATE_SHARDS-1))); do ids="$ids $(sub dg_$s $GATE_WALL $D/scripts/gen_arm_dit.py --arm ddim250 --shard $s --shard-size $GATE_SIZE --adm)"; done
elif [ "$1" = fix ]; then
  for n in 3 4 5 6 8 10; do
    for sv in dpmpp2m dpmpp3m unipc3; do
      for s in 0 1 2 3 4; do ids="$ids $(sub dx_${sv}${n}_$s $GRID_WALL $D/scripts/gen_arm_dit.py --arm ${sv}_N$n --shard $s --adm --tag-suffix _nothr)"; done
    done
  done
  dep=$(echo $ids | tr ' ' ':')
  ids="$ids $(sbatch --parsable --job-name=score_dit_nothr --output=$D/logs/score_dit_nothr.log --error=$D/logs/score_dit_nothr.log --time=02:30:00 -A fheide --mem=96G --cpus-per-task=16 --ntasks-per-node=1 --nodes=1 --dependency=afterany:$dep \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $D/scripts/score_dit.py")"
else
  for n in 3 4 5 6 8 10; do
    for sv in euler dpmpp2m dpmpp3m ipndm unipc3 heun; do
      [ $sv = heun ] && [ $((n % 2)) = 1 ] && continue
      for s in 0 1 2 3 4; do ids="$ids $(sub dc_${sv}${n}_$s $GRID_WALL $D/scripts/gen_arm_dit.py --arm ${sv}_N$n --shard $s --adm)"; done
    done
  done
fi
echo $ids
