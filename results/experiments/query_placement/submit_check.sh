#!/bin/bash
# I0c: 1,000-noise sampling check of query placement against the recipe_v2 S2 + AFS checkpoints (no training), from the worktree root after committing.
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/query_placement; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/logs
for m in sit edm2; do for n in 3 4 5 6; do
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $([ $m = sit ] && echo 00:30:00 || echo 00:50:00) -J qc_${m}_$n --output=$E/logs/check_${m}_$n.log --error=$E/logs/check_${m}_$n.log \
    --wrap "cd $R; /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python results/experiments/query_placement/check_afs.py --model $m --nfes $n")
  echo "check_${m}_$n $j $sha" | tee -a $E/jobs.txt
done; done
