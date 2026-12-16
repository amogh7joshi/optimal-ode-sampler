#!/bin/bash
# Analytic Phase B: G / linearisation / Gram jobs (fp32, TF32 off), then a CPU merge. Prints all job ids.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
cd $ROOT
Z=analytic
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4"
sub() {
  local name=$1 wall=$2 log=$3; shift 3
  sbatch --parsable -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4 --job-name=$name --time=$wall \
    --output=$log --error=$log --wrap="cd $ROOT && $ENVS && $PY -u $Z/scripts/sens_b.py $*"
}
SIT="--models sit --m 128 --m-test 128 --m-lin 16 --batch 32"
SIT10="--models sit --m 48 --m-test 48 --m-lin 16 --batch 32"
EDM="--models edm --m 256 --m-test 256 --m-lin 32 --batch 64"
IDS="$(sub anb_sit_a 00:38:00 $Z/logs/b_sit_a.log $SIT --ctls g1375c4_s_mse_N3,g1375c4_s_mse_N4)"
IDS="$IDS $(sub anb_sit_b 00:22:00 $Z/logs/b_sit_b.log $SIT --ctls g1375c4_s_mse_N5 --conds trained)"
IDS="$IDS $(sub anb_sit_c 00:22:00 $Z/logs/b_sit_c.log $SIT --ctls g1375c4_s_mse_N5 --conds init)"
IDS="$IDS $(sub anb_sit_d 00:35:00 $Z/logs/b_sit_d.log $SIT10 --ctls g1375c4_s_mse_N10 --conds trained)"
IDS="$IDS $(sub anb_sit_e 00:35:00 $Z/logs/b_sit_e.log $SIT10 --ctls g1375c4_s_mse_N10 --conds init)"
IDS="$IDS $(sub anb_edm_a 00:32:00 $Z/logs/b_edm_a.log $EDM --ctls s_mse_N3,s_mse_N4,s_mse_N5,f1_mse_N4)"
IDS="$IDS $(sub anb_edm_b 00:29:00 $Z/logs/b_edm_b.log $EDM --ctls s_mse_N10 --conds trained)"
IDS="$IDS $(sub anb_edm_c 00:29:00 $Z/logs/b_edm_c.log $EDM --ctls s_mse_N10 --conds init)"
DEP=$(echo $IDS | tr ' ' ':')
M=$(sbatch --parsable -A fheide --mem=32G --cpus-per-task=2 --time=00:10:00 --job-name=anb_merge --dependency=afterany:$DEP \
  --output=$Z/logs/b_merge.log --error=$Z/logs/b_merge.log --wrap="cd $ROOT && $PY -u $Z/scripts/merge_b.py")
echo $IDS $M | tee $Z/jobids_b.txt
