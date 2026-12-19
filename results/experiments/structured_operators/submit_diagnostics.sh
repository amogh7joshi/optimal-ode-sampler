#!/bin/bash
# Stage 1 of Directive O: one H100 job per (model, NFE, training cost), 3 seeds each. From the worktree root, after committing.
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/structured_operators; sha=$(git rev-parse --short HEAD)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
run() {  # name model costs wall control-pattern (SEED)
  local controls names
  for s in 123 124 125; do controls="$controls $M/results/experiments/${5/SEED/$s}"; names="$names ${1}_seed$s"; done
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=24G -t $4 -J od_$1 --output=$E/logs/diag_$1.log --error=$E/logs/diag_$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $PY results/experiments/structured_operators/diagnose.py --model $2 --costs $3 --controls $controls --seeds 123 124 125 --out-names $names")
  echo "diag_$1 $j $sha" | tee -a $E/jobs.txt
}
run sit_4steps_mmd_s2 sit mmd,mse 00:50:00 converged_reruns/controls/sit_4steps_mmd_s2_freeendpoint_seedSEED.json
run sit_4steps_latentmse_s2 sit mmd,mse 00:50:00 cfg_ablation/controls/g1.375_N4_mse_free_sSEED.json
run sit_6steps_mmd_s2 sit mmd 00:50:00 converged_reruns/controls/sit_6steps_mmd_s2_freeendpoint_seedSEED.json
run edm2_4steps_mmd_s2 edm2 mmd 01:30:00 converged_reruns/controls/edm2_4steps_mmd_s2_freeendpoint_seedSEED.json
run edm2_6steps_mmd_s2 edm2 mmd 01:50:00 converged_reruns/controls/edm2_6steps_mmd_s2_freeendpoint_seedSEED.json
