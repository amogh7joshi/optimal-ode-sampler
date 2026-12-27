#!/bin/bash
# Directive J, J0a: published sampler (63 calls), three 50k sets = generate_images.py seeds 0-49999, 50000-99999, 100000-149999.
# From the worktree root, after committing.
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/uncond_autog; mkdir -p $E/logs $E/scores
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
for k in 0 1 2; do
  x=edm2uncondautog_63calls_published_set$k
  j=$(sbatch --parsable -A fheide --gres=gpu:h100:1 --cpus-per-task=8 --mem=12G -t 02:45:00 -J ua_published_set$k --output=$E/logs/$x.log --error=$E/logs/$x.log \
    --wrap "set -e; cd $R; $PY scripts/evaluate.py --model edm2_uncond_autog --solver published --start-index $((k * 50000)) --out $E/scores/${x}_50k.json")
  echo "$x $j $sha sanity" | tee -a $E/jobs.txt
done
