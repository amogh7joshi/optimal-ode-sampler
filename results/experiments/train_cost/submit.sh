#!/bin/bash
# Directive R part B, low priority: arm 3 on SiT at NFE 3-5 trained once more on an H100 (timing only, never scored), and the sampling time of every method at NFE 4. After committing.
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; X=$M/results/experiments; E=$X/train_cost; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/controls $E/sampling $E/logs $E/tracker
job() {  # name wall command
  j=$(sbatch --parsable -A fheide --nice=300 --gres=gpu:h100:1 --cpus-per-task=8 --mem=24G -t $2 -J tc_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3")
  echo "$1 $j $sha" | tee -a $E/jobs.txt
}
for cell in "3 01:15:00" "4 01:25:00" "5 01:40:00"; do set -- $cell
  x=sit_${1}steps_mmd_fixedafs_firstsum_seed123_h100timing
  job $x $2 "$PY scripts/train.py --model sit --nfe $1 --seed 123 --fixed-first-step sum_free --recipe-v2 --out $E/controls/$x.json"
done
T="$PY results/experiments/train_cost/time_sampling.py"; Q=$X/query_placement/controls; S=$X/recipe_v2/controls
job sampling_sit 01:05:00 "$T --model sit --control $Q/sit_4steps_mmd_fixedafs_firstsum_seed123.json --out $E/sampling/sit_ours_arm3.json; \
$T --model sit --control $S/sit_4steps_mmd_s2_freeendpoint_seed123.json --out $E/sampling/sit_ours_s2.json; \
$T --model sit --control $X/cfg_baselines/step1/controls/sit_4steps_dss_official_seed0.json --out $E/sampling/sit_dss.json; \
$T --model sit --solver unipc3 --out $E/sampling/sit_unipc3.json"
job sampling_edm2 01:30:00 "$T --model edm2 --control $Q/edm2_4steps_mmd_fixedafs_firstsum_seed123.json --out $E/sampling/edm2_ours_arm3.json; \
$T --model edm2 --control $S/edm2_4steps_mmd_s2_freeendpoint_seed123.json --out $E/sampling/edm2_ours_s2.json; \
$T --model edm2 --official gas --out $E/sampling/edm2_gas.json; $T --model edm2 --official gits --out $E/sampling/edm2_gits.json; \
$T --model edm2 --solver unipc3 --out $E/sampling/edm2_unipc3.json"
