#!/bin/bash
# Directive T 2d (amended): every arm from its standard start, 1500 steps x batch 32 (method T2), MMD, seeds 123-125.
# SiT (CFG 1.375) and EDM2 (autoguidance 1.4), NFE 4 and 6: s2, s4, relaxedguidance, s2_afs, s2_afs_consistency.
# Deterministic vs fresh noise (SiT): noise at NFE 6 and 8 (--noise 0.3), deterministic = s2 at NFE 6 (above) and 8 (here).
# Each: FID-50k + FD-DINOv2, FID-10k (val noise; the guidance gate), held-out MMD (precise path, OC_FAST=0).
# No bf16 on either model (precision_check): EDM2 own fp16 U-Net + TF32, SiT fp32 + TF32 + torch.compile. usage: submit.sh sit|edm2 "4 6" (2d) or "3 5" (Directive R2)
# Walls (x1.5 of measured): SiT 1500 x 1.7 / 2.3 / 3.0 s (NFE 4 / 6 / 8) + evals 12 + 3 + 3 min -> 1:35 / 1:55 / 2:30; EDM2 1500 x 3.3-3.75 s + evals 22 + 5 + 3 -> 3:10.
set -e
m=$1; nfes=${2:-4 6}; cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/converged_reruns; sha=$(git rev-parse --short HEAD)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/logs $E/controls $E/scores $E/heldout
run() {  # arm nfe flags
  local s n c j wall=03:10:00
  [ $m = sit ] && case $2 in 3|4) wall=01:40:00;; 5|6) wall=02:05:00;; 8) wall=02:30:00;; esac
  for s in 123 124 125; do
    n=${m}_${2}steps_mmd_$1_seed$s; c=$E/controls/$n.json
    j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $wall -J cr_$n --output=$E/logs/$n.log --error=$E/logs/$n.log \
      --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $c ] || $PY scripts/train.py --model $m --nfe $2 --seed $s $3 --out $c; \
$PY scripts/evaluate.py --model $m --control $c --out $E/scores/${n}_50k.json; \
$PY scripts/evaluate.py --model $m --control $c --noise val --count 10000 --no-dino --out $E/scores/${n}_val10k.json; \
OC_FAST=0 $PY results/experiments/latent_conventions/heldout.py --model $m --control $c --out $E/heldout/$n.json")
    echo "$n $j $sha" | tee -a $E/jobs.txt
  done
}
for n in $nfes; do
  run s2_freeendpoint $n "--space S2_full_history"; run s4 $n "--space S4_unrestricted_causal"; run relaxedguidance $n "--relax-guidance"
  run s2_afs $n "--afs"; run s2_afs_consistency $n "--afs --relax consistency"
done
if [ $m = sit ] && [ "$nfes" = "4 6" ]; then run s2_freeendpoint 8 "--space S2_full_history"; for n in 6 8; do run s2_noise $n "--noise 0.3"; done; fi
