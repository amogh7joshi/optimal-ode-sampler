#!/bin/bash
# usage: bash sit_xl2/grid/ld3_s1e4/scripts/submit.sh ; from the repo root. LD3 with sigma_max 1e4, SiT + FlowDCN, N4/N6, seed 123: gate -> train (afterok gate) -> gens -> score.
R=.
SC=$R/sit_xl2/grid/scripts
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
DL=2026-12-10T10:30:00
SM="--sigma-max 10000"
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
  D=${ROOT[$md]}/grid/ld3_s1e4
  mkdir -p $D/logs
  cat > $D/README.md <<EOT
# LD3 with sigma_max 1e4 on $md (grid LD3 cell, 1 seed)
sigma_max 80 vs 1e4 gap = measurement of start-truncation cost.
Same recipe as ../ld3 (flow_learned.py --sigma-max 10000; every SMAX use honours it; EDM range 1e4 -> 0.002, rho 7); seed 123, N4 and N6, refs teacher, eval via gen_grid.py + score scripts.
Gate: init == model's UniPC-3 on the same grid, rel L2 < 1e-4, plus 32-step DPM-Solver++(3M) on the 1e4 EDM grid vs refs (16 noises) < 0.1 (GS reference 0.088 SiT / 0.051 FlowDCN). Numbers appended below / gate.json.
Rows: grid_ld3s1e4_N<n>_s123_cfg1.375ch4. Job ids: jobs.txt.
EOT
  g=$(sub $D gate_ld3s1e4_$md 00:15:00 "" gpu $PY -I -u $SC/flow_learned.py gate --model $md --method ld3 $SM) || exit 1
  for n in 4 6; do
    s=123
    t=$(sub $D tr_ld3s1e4_${md}_N${n}_s$s 00:40:00 afterok:$g gpu $PY -I -u $SC/flow_learned.py ld3 --model $md --n $n --seed $s $SM) || exit 1
    G="$PY -I -u $SC/gen_grid.py --model $md --method ld3 --n $n --seed $s $SM --shards"
    if [ $md = sit ]; then
      a=$(sub $D g_ld3s1e4_${md}_N${n}_s${s}_012 00:38:00 afterok:$t gpu $G 0 1 2) || exit 1
      b=$(sub $D g_ld3s1e4_${md}_N${n}_s${s}_34 00:28:00 afterok:$t gpu $G 3 4) || exit 1
      gens=":$a:$b"
      sub $D sc_ld3s1e4_${md}_N$n 01:30:00 afterany$gens cpu $PY -I -u $SC/score_sit_grid.py grid_ld3s1e4_N${n}_ > /dev/null || exit 1
    else
      a=$(sub $D g_ld3s1e4_${md}_N${n}_s${s}_01 ${PAIR[$n]} afterok:$t gpu $G 0 1) || exit 1
      b=$(sub $D g_ld3s1e4_${md}_N${n}_s${s}_23 ${PAIR[$n]} afterok:$t gpu $G 2 3) || exit 1
      c=$(sub $D g_ld3s1e4_${md}_N${n}_s${s}_4 ${ONE[$n]} afterok:$t gpu $G 4) || exit 1
      gens=":$a:$b:$c"
      sub $D sc_ld3s1e4_${md}_N$n 01:30:00 afterany$gens cpu flock $R/flowdcn/grid/score_fdcn.lock $PY -I -u $R/flowdcn/scripts/score_fdcn.py > /dev/null || exit 1
    fi
  done
done
