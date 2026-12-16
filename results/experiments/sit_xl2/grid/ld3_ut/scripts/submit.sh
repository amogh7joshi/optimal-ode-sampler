#!/bin/bash
# usage: bash sit_xl2/grid/ld3_ut/scripts/submit.sh ; from the repo root. LD3 uniform-t init (--init-grid uniform_t) with sigma_max 1e4, SiT + FlowDCN, N4/N6, seed 123: gate -> train (afterok gate) -> gens -> score.
R=.
SC=$R/sit_xl2/grid/scripts
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
DL=2026-12-10T10:30:00
SM="--sigma-max 10000 --init-grid uniform_t"
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export SIT_GUIDANCE=g1375c4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
declare -A ROOT=([sit]=$R/sit_xl2 [fdcn]=$R/flowdcn)
declare -A PAIR=([4]=00:28:00 [6]=00:32:00)
declare -A ONE=([4]=00:15:00 [6]=00:17:00)
sub() {
  dir=$1; name=$2; tl=$3; dep=$4; kind=$5; shift 5
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  res="--gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4"; [ $kind = cpu ] && res="--mem=64G --cpus-per-task=16"
  j=$(sbatch --parsable --nice=50 $depflag --deadline=$DL --job-name=$name --output=$dir/logs/$name.log --error=$dir/logs/$name.log --time=$tl -A fheide $res \
    --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $*") || { echo "REFUSED $name" >&2; return 1; }
  echo "$j $name $tl ${dep:-none}" >> $dir/jobs.txt
  echo $j
}
for md in sit fdcn; do
  D=${ROOT[$md]}/grid/ld3_ut
  mkdir -p $D/logs
  cat > $D/README.md <<EOT
# LD3 uniform-t init on $md (grid cell, 1 seed)
--init-grid uniform_t: timestep logits set so the init grid is exactly uniform in flow t from 1/(1+1e4) to 1/1.002 (softmax(p1) proportional to lambda increments; lambda = -log sigma, sigma=(1-t)/t). Otherwise the ld3_s1e4 recipe (sigma_max 1e4, seed 123, N4/N6, last iterate).
Gate: untrained uniform_t LD3 == UniPC-3 on the same grid, rel L2 < 1e-4 (+ grid uniformity dev, + 32-step DPM-Solver++(3M) vs refs). Numbers below / gate.json.
Rows: grid_ld3ut_N<n>_s123_cfg1.375ch4. Job ids: jobs.txt.
EOT
  g=$(sub $D gate_ld3ut_$md 00:15:00 "" gpu $PY -I -u $SC/flow_learned.py gate --model $md --method ld3 $SM) || exit 1
  for n in 4 6; do
    s=123
    t=$(sub $D tr_ld3ut_${md}_N${n}_s$s 00:40:00 afterok:$g gpu $PY -I -u $SC/flow_learned.py ld3 --model $md --n $n --seed $s $SM) || exit 1
    G="$PY -I -u $SC/gen_grid.py --model $md --method ld3 --n $n --seed $s $SM --shards"
    if [ $md = sit ]; then
      a=$(sub $D g_ld3ut_${md}_N${n}_s${s}_012 00:38:00 afterok:$t gpu $G 0 1 2) || exit 1
      b=$(sub $D g_ld3ut_${md}_N${n}_s${s}_34 00:28:00 afterok:$t gpu $G 3 4) || exit 1
      gens=":$a:$b"
      sub $D sc_ld3ut_${md}_N$n 01:30:00 afterany$gens cpu $PY -I -u $SC/score_sit_grid.py grid_ld3ut_N${n}_s123_ > /dev/null || exit 1
    else
      a=$(sub $D g_ld3ut_${md}_N${n}_s${s}_01 ${PAIR[$n]} afterok:$t gpu $G 0 1) || exit 1
      b=$(sub $D g_ld3ut_${md}_N${n}_s${s}_23 ${PAIR[$n]} afterok:$t gpu $G 2 3) || exit 1
      c=$(sub $D g_ld3ut_${md}_N${n}_s${s}_4 ${ONE[$n]} afterok:$t gpu $G 4) || exit 1
      gens=":$a:$b:$c"
      sub $D sc_ld3ut_${md}_N$n 01:30:00 afterany$gens cpu flock $R/flowdcn/grid/score_fdcn.lock $PY -I -u $R/flowdcn/scripts/score_fdcn.py > /dev/null || exit 1
    fi
  done
done
