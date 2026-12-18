#!/bin/bash
# Directive T amendment: is bf16 behind the EDM2 NFE 6 seed-123 gap (old wall-clock run FID-10k 6.41 at 403 steps; calibration
# snapshot 7.47 at 600 steps)? S2 under MMD, seed 123, identical settings, 3 repeats per path: old = OC_FAST=0 (EDM2's own
# fp16 U-Net, TF32, decode chunk 2, plain Adam), new = the bf16 defaults. 1500 steps, running average also saved at 403 and 600.
# Every control is scored on the SAME (old) path: FID-10k (val noise) and held-out MMD. rescore: the two original controls, too.
# Jobs run from a frozen clone of the committed code. Walls: 1500 x 3.7 s + 3 x (4.7 + 2) min ~ 113 min, x1.5 -> 2:50; MaxRSS <= 4G.
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/precision_check; sha=$(git rev-parse --short HEAD)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/logs $E/controls $E/scores $E/heldout
score() { echo "OC_FAST=0 $PY scripts/evaluate.py --model edm2 --control $1 --noise val --count 10000 --no-dino --out $E/scores/$2_val10k.json; OC_FAST=0 $PY results/experiments/latent_conventions/heldout.py --model edm2 --control $1 --out $E/heldout/$2.json;"; }
sub() { j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=12G -t $2 -J pc_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3"); echo "$1 $j $sha" | tee -a $E/jobs.txt; }
for path in old new; do f=$([ $path = old ] && echo 0 || echo 1); for r in 1 2 3; do
  n=edm2_6steps_mmd_s2_freeendpoint_seed123_${path}path_repeat$r; c=$E/controls/$n
  sub $n 02:50:00 "OC_FAST=$f $PY scripts/train.py --model edm2 --nfe 6 --seed 123 --space S2_full_history --steps 1500 --checkpoints 403,600 --out $c.json; $(score $c.json ${n}_step1500) $(score ${c}_step403.json ${n}_step403) $(score ${c}_step600.json ${n}_step600)"
done; done
sub rescore_originals 00:30:00 "$(score $M/results/experiments/endpoint/controls/edm2_N6_s123_A1.json original_old_403) $(score $M/results/experiments/stop_rule/controls/edm2_6steps_mmd_s2_freeendpoint_stopc1_seed123_c2.json original_calibration_600)"
