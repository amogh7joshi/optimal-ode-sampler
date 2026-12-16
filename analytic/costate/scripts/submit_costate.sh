#!/bin/bash
# Costate exploration (SiT g1375c4, M=128 held-out): cov -> {bwd multistep, bwd ref halves} -> CPU analysis. Prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
cd $ROOT
Z=analytic/costate
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4"
sub() {
  local name=$1 wall=$2 log=$3 dep=$4; shift 4
  sbatch --parsable -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4 --job-name=$name --time=$wall $dep \
    --output=$log --error=$log --wrap="cd $ROOT && $ENVS && $PY -u $Z/scripts/costate.py $*"
}
C=$(sub cst_cov 00:22:00 $Z/logs/cov.log "" --mode cov --m 128 --chunk 16)
D="--dependency=afterok:$C"
B1=$(sub cst_bms 00:26:00 $Z/logs/bwd_ms.log "$D" --mode bwd --m 128 --chunk 16 --solvers euler_N3,euler_N5,euler_N10,euler_N20,mse_N3,mse_N5,mse_N10,mmd_N3,mmd_N5,mmd_N10)
B2=$(sub cst_bref0 00:28:00 $Z/logs/bwd_ref0.log "$D" --mode bwd --m 128 --chunk 16 --solvers ref --lo 0 --hi 64)
B3=$(sub cst_bref1 00:28:00 $Z/logs/bwd_ref1.log "$D" --mode bwd --m 128 --chunk 16 --solvers ref --lo 64 --hi 128)
A=$(sbatch --parsable -A fheide --mem=48G --cpus-per-task=4 --time=00:15:00 --job-name=cst_an --dependency=afterok:$B1:$B2:$B3 \
  --output=$Z/logs/analyze.log --error=$Z/logs/analyze.log \
  --wrap="cd $ROOT && $PY -u -c \"import sys; from pathlib import Path; sys.path.insert(0, '$Z/scripts'); import costate_analyze as c; c.analyze(Path('$Z/raw'), Path('$Z/figs'))\" && cp $Z/summary_raw.txt $Z/summary.txt")
echo $C $B1 $B2 $B3 $A | tee $Z/jobids.txt
