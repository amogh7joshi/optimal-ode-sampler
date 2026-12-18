#!/bin/bash
# The EDM2 precision check repeated on SiT NFE 6 (decision_rule_sit.md): S2 under MMD, seed 123, identical settings, 3 repeats per path:
# old = OC_FAST=0 (fp32 network, TF32), new = the SiT bf16 defaults. 1500 steps, also saved at 600; all scored on the old path.
# Walls: old 1500 x 2.8 s + 2 x (4 + 2) min = 82 -> 2:05; new 1500 x 1.1 s + 12 = 40 -> 1:00.
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/precision_check; sha=$(git rev-parse --short HEAD)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
score() { echo "OC_FAST=0 $PY scripts/evaluate.py --model sit --control $1 --noise val --count 10000 --no-dino --out $E/scores/$2_val10k.json; OC_FAST=0 $PY results/experiments/latent_conventions/heldout.py --model sit --control $1 --out $E/heldout/$2.json;"; }
for path in old new; do f=$([ $path = old ] && echo 0 || echo 1); for r in 1 2 3; do
  n=sit_6steps_mmd_s2_freeendpoint_seed123_${path}path_repeat$r; c=$E/controls/$n
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $([ $path = old ] && echo 02:05:00 || echo 01:00:00) -J pc_$n \
    --output=$E/logs/$n.log --error=$E/logs/$n.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
OC_FAST=$f $PY scripts/train.py --model sit --nfe 6 --seed 123 --space S2_full_history --steps 1500 --checkpoints 600 --out $c.json; $(score $c.json ${n}_step1500) $(score ${c}_step600.json ${n}_step600)")
  echo "$n $j $sha" | tee -a $E/jobs.txt
done; done
