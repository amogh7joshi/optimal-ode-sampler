#!/bin/bash
# Directive J4 on H100s, from the worktree root after committing: GAS, then arm 3, then GS, GITS, DSS, LD3, AMED and two teacher FIDs (order by --nice).
# Walls: GAS / GS 1.4 x their conditional EDM2 runs (21-26.5 h / 4.4-8.6 h, resumable every 2,000 steps); arm 3 as S2 + AFS; the rest from L4 smoke timings.
ONLY=${1:-.}   # optional: only the jobs whose name matches this pattern
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/uncond_autog; mkdir -p $E/logs $E/scores $E/controls
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall nice command
  [[ $1 =~ $ONLY ]] || return 0
  j=$(sbatch --parsable -A fheide --nice=$3 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 -J ul_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
    --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LB_CHECKPOINT=1 LB_DSS_RECIPE=paper; $4")
  echo "$1 $j $sha learned" | tee -a $E/jobs.txt
}
m="--model edm2_uncond_autog"; score() { echo "$PY scripts/evaluate.py $m --control $E/controls/$1.json --out $E/scores/${1}_50k.json"; }
baseline() {  # method nfe wall nice
  local x=edm2uncondautog_${2}steps_${1}_official_seed0
  job $x $3 $4 "[ -f $E/controls/$x.json ] || $PY scripts/train_baseline.py $m --method $1 --nfe $2 --seed 0 --out $E/controls/$x.json; $(score $x)"
}
for n in 3 4 5 6; do baseline gas $n 1-13:00:00 0; done
wall=([3]=03:00:00 [4]=03:10:00 [5]=03:20:00 [6]=03:30:00)
for n in 3 4 5 6; do for k in 123 124 125; do
  x=edm2uncondautog_${n}steps_mmd_fixedafs_firstsum_seed$k
  job $x ${wall[$n]} 20 "[ -f $E/controls/$x.json ] || $PY scripts/train.py $m --nfe $n --seed $k --fixed-first-step sum_free --recipe-v2 --out $E/controls/$x.json; $(score $x); \
$PY results/experiments/hparam_tuning/heldout.py $m --control $E/controls/$x.json --out $E/heldout"
done; done
gs=([3]=07:00:00 [4]=09:00:00 [5]=11:00:00 [6]=13:00:00)
for n in 3 4 5 6; do baseline gits $n 00:50:00 40; baseline dss $n 10:00:00 40; baseline ld3 $n 02:30:00 40; baseline amed $n 02:00:00 40; baseline gs $n ${gs[$n]} 40; done
job edm2uncondautog_20calls_teachergas 01:15:00 60 "$PY results/experiments/uncond_autog/teacher_fid.py --teacher gas --out $E/scores/edm2uncondautog_20calls_teachergas_50k.json"
job edm2uncondautog_100calls_teacherdss 04:30:00 60 "$PY results/experiments/uncond_autog/teacher_fid.py --teacher dss --out $E/scores/edm2uncondautog_100calls_teacherdss_50k.json"
