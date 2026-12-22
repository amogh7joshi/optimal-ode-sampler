#!/bin/bash
# Directive F Stage 1: S2 and the budget arms under recipe_v2. usage: submit_stage1.sh   (from the worktree root, after committing)
#   S2: SiT NFE 3 4 5 6 8, EDM2 3 4 5 6, FlowDCN 3 4 5 6 8; relaxed guidance, S2 + AFS, S4, 4-band structured weights: SiT and EDM2 NFE 3-6.
#   The S2 and S4 runs at NFE 4 and 6 (SiT, EDM2) are taken from hparam_tuning/confirm (same recipe); EDM2's are rescored (new P / R reference).
# Prerequisite jobs: the FlowDCN bank of 5,000, EDM2's 10,000 real reference images.
# Walls = 1.4 x measured: SiT N4 78 min, N6 102; EDM2 N4 142, N6 157 (hparam_tuning/confirm); FlowDCN from its batch-16 step time x4 x1.35 + scoring.
set -e
cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/recipe_v2; H=$M/results/experiments/hparam_tuning/confirm
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
job() {  # name wall dependency command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 ${3:+--dependency=afterok:$3} -J rv_$1 \
    --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4")
  echo "$1 $j $sha stage1" | tee -a $E/jobs.txt
}
wall() {
  case $1$2 in sit3) echo 01:35:00;; sit4) echo 01:50:00;; sit5) echo 02:10:00;; sit6) echo 02:25:00;; sit8) echo 03:00:00;; edm2[345]) echo 03:25:00;; edm26) echo 03:45:00;;
    flowdcn3) echo 03:15:00;; flowdcn4) echo 03:55:00;; flowdcn5) echo 04:30:00;; flowdcn6) echo 05:10:00;; flowdcn8) echo 06:20:00;; esac
}
score() { echo "$PY scripts/evaluate.py --model $1 --control $E/controls/$2.json --out $E/scores/${2}_50k.json"; }
run() {  # model nfe arm flags
  local s n
  for s in 123 124 125; do
    n=${1}_${2}steps_mmd_$3_seed$s
    if [ -f $H/controls/${n/_seed/_combined_seed}.json ] && [ $3 != s2_afs ]; then
      cp -n $H/controls/${n/_seed/_combined_seed}.json $E/controls/$n.json; cp -n $H/heldout/${n/_seed/_combined_seed}.json $E/heldout/$n.json
      if [ $1 = edm2 ]; then job rescore_$n 00:50:00 $ref "$(score $1 $n)"; else cp -n $H/scores/${n/_seed/_combined_seed}_50k.json $E/scores/${n}_50k.json; fi
      continue
    fi
    case $1 in edm2) dep=$ref;; flowdcn) dep=$bank;; *) dep=;; esac
    job $n $(wall $1 $2) "$dep" "[ -f $E/controls/$n.json ] || $PY scripts/train.py --model $1 --nfe $2 --seed $s $4 --recipe-v2 --out $E/controls/$n.json; \
$(score $1 $n); $PY results/experiments/hparam_tuning/heldout.py --model $1 --control $E/controls/$n.json --out $E/heldout"
  done
}
job reference10k_edm2 00:40:00 "" "$PY scripts/make_reference10k.py"; ref=$j
job bank5k_flowdcn 02:00:00 "" "$PY results/experiments/recipe_v2/make_bank5k_flowdcn.py"; bank=$j
S2="--space S2_full_history"
for n in 3 4 5 6 8; do run sit $n s2_freeendpoint "$S2"; done
for n in 3 4 5 6; do run edm2 $n s2_freeendpoint "$S2"; done
for n in 3 4 5 6 8; do run flowdcn $n s2_freeendpoint "$S2"; done
for m in sit edm2; do for n in 3 4 5 6; do
  run $m $n s4 "--space S4_unrestricted_causal"; run $m $n s2_afs "--afs"; run $m $n relaxedguidance "--relax-guidance"; run $m $n frequency4 "--structured-weights frequency4"
done; done
