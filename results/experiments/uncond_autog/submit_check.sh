#!/bin/bash
# Directive J1b, Check 2 (convergence, 50k, unconditional) and the 50k repeats of Check 3 (conditional EDM2, 6 calls) on H100s; code frozen at a614d51.
# Walls: 1.5 x (calls x 50k at the measured 555 guided calls / s + 17 min of decoding and scoring).
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/uncond_autog; R=$M/.claude/run-snapshots/a614d51
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); S=$M/.claude/run-snapshots/$sha
[ -d $S ] || { git clone -q . $S; ln -s $M/data $S/data; ln -s $M/third_party $S/third_party; }
job() {  # name wall command
  j=$(sbatch --parsable -A fheide --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 -J uc_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3")
  echo "$1 $j a614d51 check" | tee -a $E/jobs.txt
}
for s in dpmpp3m unipc3; do
  for c in "8 00:45:00" "16 01:05:00" "32 01:40:00"; do set -- $c
    x=edm2uncondautog_${1}steps_$s; job $x $2 "$PY scripts/evaluate.py --model edm2_uncond_autog --solver $s --nfe $1 --out $E/scores/${x}_50k.json"
  done
  x=edm2_6steps_$s; job check_$x 00:45:00 "$PY scripts/evaluate.py --model edm2 --solver $s --nfe 6 --out $E/check/${x}_50k.json"
done
job edm2uncondautog_15calls_published 01:05:00 "$PY $S/results/experiments/uncond_autog/solver_check.py --code $R heun --steps 8 --out $E/scores/edm2uncondautog_15calls_published_50k.json"
job edm2uncondautog_31calls_published 01:40:00 "$PY $S/results/experiments/uncond_autog/solver_check.py --code $R heun --steps 16 --out $E/scores/edm2uncondautog_31calls_published_50k.json"
