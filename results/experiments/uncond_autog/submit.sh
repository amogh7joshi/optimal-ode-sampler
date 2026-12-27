#!/bin/bash
# Directive J, J1-J3 on H100s, from the worktree root after committing. J1 and J2 start together; J3 waits for the J1 bank.
# Walls: 1.4 x the conditional EDM2 recipe_v2 runs (N3 128 min, N4 136, N5 143, N6 150: train + 50k score + held-out); solvers from their 50k scoring (~22 min).
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/uncond_autog; mkdir -p $E/logs $E/scores $E/controls $E/heldout
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall dependency command
  j=$(sbatch --parsable -A fheide --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 ${3:+--dependency=afterok:$3} -J ua_$1 \
    --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4")
  echo "$1 $j $sha" | tee -a $E/jobs.txt
}
ev="$PY scripts/evaluate.py --model edm2_uncond_autog"
job edm2uncondautog_teacher 00:30:00 "" "$PY results/experiments/uncond_autog/make_teacher.py"; bank=$j
for n in 3 4 5 6; do for s in euler ipndm dpmpp3m unipc3; do
  x=edm2uncondautog_${n}steps_$s; job $x 00:45:00 "" "$ev --solver $s --nfe $n --out $E/scores/${x}_50k.json"
done; done
wall=([3]=03:00:00 [4]=03:10:00 [5]=03:20:00 [6]=03:30:00)
for n in 3 4 5 6; do for a in "s2_freeendpoint:--space S2_full_history" "s2_afs:--afs"; do for k in 123 124 125; do
  x=edm2uncondautog_${n}steps_mmd_${a%%:*}_seed$k; c=$E/controls/$x.json
  job $x ${wall[$n]} $bank "[ -f $c ] || $PY scripts/train.py --model edm2_uncond_autog --nfe $n --seed $k ${a#*:} --recipe-v2 --out $c; \
$ev --control $c --out $E/scores/${x}_50k.json; $PY results/experiments/hparam_tuning/heldout.py --model edm2_uncond_autog --control $c --out $E/heldout"
done; done; done
