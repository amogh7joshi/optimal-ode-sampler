#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 02:30:00
#SBATCH -J cfg_teacher
#SBATCH --output=results/experiments/cfg_ablation/logs/teacher_data.log
#SBATCH --error=results/experiments/cfg_ablation/logs/teacher_data.log
# SiT-XL/2 teacher data (dopri5 1e-5) at CFG 1.0, 2.0, 3.0 -> data/training/sit_cfg{1.0,2.0,3.0}. One job, resumable (finished splits are skipped).
# Step 1 regression: CFG 1.375 val + calib_s123 vs data/training/sit, CFG 1.0 calib_s123/val/test vs the historical nocfg refs (noise/labels must be
# bit-identical or the job aborts via set -e), bank feature function check. Temp folder deleted at the end.
# Walls (audit x1.3): regression ~780 s, CFG 1.0 ~1100 s, CFG 2.0 and 3.0 ~2800 s each, + loads  => ~6700 s of 9000 s.
# Submit from the repo root: sbatch results/experiments/cfg_ablation/teacher_data.sbatch
set -e
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
TMP=data/training/_regress_tmp
E=results/experiments/cfg_ablation
$PY scripts/make_teacher_data.py --model sit --guidance 1.375 --splits val,calib_s123 --out $TMP/g1.375 --compare data/training/sit
$PY scripts/make_teacher_data.py --model sit --guidance 1.0 --splits calib_s123,val,test --out $TMP/g1.0 --compare nocfg
$PY $E/feature_check.py $E/feature_check.json
cp $TMP/g1.375/compare.json $E/regression_g1.375.json
cp $TMP/g1.0/compare.json $E/regression_g1.0.json
rm -rf $TMP
for g in 1.0 2.0 3.0; do
  $PY scripts/make_teacher_data.py --model sit --guidance $g --out data/training/sit_cfg$g
done
