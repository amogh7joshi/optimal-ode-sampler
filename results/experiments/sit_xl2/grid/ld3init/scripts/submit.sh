#!/bin/bash
# usage: bash sit_xl2/grid/ld3init/scripts/submit.sh ; from the repo root. Untrained LD3 init (uniform-logSNR UniPC-3), SiT N3/N4, sigma_max 80 and 1e4: 50k ADM gens -> score. Rows grid_ld3init_s<80|1e4>_N<n>_cfg1.375ch4.
R=.
SC=$R/sit_xl2/grid/scripts
D=$R/sit_xl2/grid/ld3init
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
DL=2026-12-10T10:30:00
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export SIT_GUIDANCE=g1375c4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
sub() {
  name=$1; tl=$2; dep=$3; kind=$4; shift 4
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  res="--gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4"; [ $kind = cpu ] && res="--mem=64G --cpus-per-task=16"
  j=$(sbatch --parsable $depflag --deadline=$DL --job-name=$name --output=$D/logs/$name.log --error=$D/logs/$name.log --time=$tl -A fheide $res --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $*") || { echo "REFUSED $name" >&2; return 1; }
  echo "$j $name $tl ${dep:-none}" >> $D/jobs.txt
  echo $j
}
for sm in 80 10000; do
  tag=$([ $sm = 80 ] && echo s80 || echo s1e4)
  for n in 3 4; do
    G="$PY -I -u $SC/gen_grid.py --model sit --method ld3 --init --sigma-max $sm --n $n --seed 123 --shards"
    a=$(sub gi_${tag}_N${n}_012 00:38:00 "" gpu $G 0 1 2) || exit 1
    b=$(sub gi_${tag}_N${n}_34 00:28:00 "" gpu $G 3 4) || exit 1
    sub sci_${tag}_N$n 01:30:00 afterany:$a:$b cpu $PY -I -u $SC/score_sit_grid.py grid_ld3init_${tag}_N${n}_ > /dev/null || exit 1
  done
done
