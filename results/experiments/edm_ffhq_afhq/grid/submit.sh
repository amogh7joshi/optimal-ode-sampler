#!/bin/bash
# submits gates + dependent LD3 (3 seeds) and DSS (1 seed) cells for FFHQ-64 / AFHQv2-64, N3-6; every job carries --deadline 15:30Z Dec 10 (Slurm drops jobs that cannot end by then)
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments; G=$ROOT/edm_ffhq_afhq/grid
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
DL=$(date -d "2026-12-10 15:30:00 UTC" +%Y-%m-%dT%H:%M:%S); NOW=$(date -u +%s); END=$(date -d "2026-12-10 15:30:00 UTC" +%s)
echo "now $(date -u) deadline $DL (UTC; node tz $(date +%Z)) budget_s $((END-NOW))"
sub() { # method name time dep cmd
  local m=$1 name=$2 t=$3 dep=$4; shift 4
  local log=$G/$m/logs/$name.log
  local depa=(); [ -n "$dep" ] && depa=(--dependency=afterok:$dep --kill-on-invalid-dep=yes)
  local jid=$(sbatch --parsable -A fheide --mem=32G --cpus-per-task=8 --gres=gpu:1 --exclude=tiger-g06c1g4 --time=$t --job-name=$name --output=$log --error=$log --deadline=$DL "${depa[@]}" --wrap "cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && $*")
  echo "$m $name $jid dep=${dep:-none} wall=$t" | tee -a $G/$m/jobs.txt >&2
  echo $jid
}
for ds in ffhq afhqv2; do
  g=$(sub ld3 ${ds}_ld3_gate 00:10:00 "" bash $G/ld3/scripts/ld3_gate.sh $ds)
  for sd in 0 1 2; do for k in 3 4 5 6; do sub ld3 ${ds}_ld3_N${k}_s$sd 02:00:00 $g bash $G/ld3/scripts/ld3_job.sh $ds $k $sd > /dev/null; done; done
  gd=$(sub dss ${ds}_dss_gate 00:10:00 "" DS=$ds $PY -I $G/dss/scripts/dss64.py gate)
  ta=$(sub dss ${ds}_dss_train_N34 11:00:00 $gd DS=$ds $PY -I $G/dss/scripts/dss64.py train --ns 3 4 --cap-s 37800)
  tb=$(sub dss ${ds}_dss_train_N56 11:00:00 $gd DS=$ds $PY -I $G/dss/scripts/dss64.py train --ns 5 6 --cap-s 37800)
  sub dss ${ds}_dss_eval 00:40:00 $ta:$tb DS=$ds $PY -I $G/dss/scripts/dss64.py eval --ns 3 4 5 6 > /dev/null
done
