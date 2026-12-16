#!/bin/bash
# usage: bash sit_xl2/bench/scripts/submit_classical.sh ; from the repo root. Prints all job ids space-separated.
# Wave 2 (from submit_classical.sh): classical grid at g15c3 and nocfg. Original wave 1 header: classical grid at g1375c4 (50k, --adm, shards 0-4) + variable-step AB on learned timesteps at g15c3. ipndm_N is identical to ab4_N on a uniform grid, so not submitted.
B=sit_xl2/bench
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
# wall = 1.3 x measured runtime + 2 min; runtime (s) with --adm = 465 + 27 (NFE - 3) under CFG, 384 + 13.5 NFE without (measured 2026-12-06)
tl() {
  n=$(echo $1 | sed -E 's/.*_N([0-9]+).*/\1/')
  case $1 in *cfg1ch4*) echo "(1.3 * (384 + 13.5 * $n) + 120 + 59) / 60" ;; *) echo "(1.3 * (465 + 27 * ($n - 3)) + 120 + 59) / 60" ;; esac | bc
}
sub() {
  name=$1; shift
  sbatch --parsable --job-name=$name --output=$B/logs/$name.log --error=$B/logs/$name.log --time=$(tl $name) -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $B/scripts/gen_arm.py $*"
}
run() {
  arm=$1; tag=$2; shift 2
  for s in 0 1 2 3 4; do
    [ -f $B/feats_adm/${arm}_${tag}_shard$s.npz ] && continue
    sub c_${arm}_${tag}_$s --arm $arm --shard $s --adm "$@"
  done
}
for g in "cfg1.5 --cfg 1.5" "cfg1ch4 --cfg 1.0 --cfg-all-channels"; do
  set -- $g; tag=$1; shift; flags="$*"
  for n in 2 3 4 5 6 8 10 15 20; do
    for a in euler ab2 ab3 ab4 dpmpp2m unipc3; do run ${a}_N$n $tag $flags; done
  done
  for n in 2 4 6 8 10 20; do
    for a in heun midpoint; do run ${a}_N$n $tag $flags; done
  done
done
