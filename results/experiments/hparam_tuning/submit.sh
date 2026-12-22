#!/bin/bash
# Directive H: tune the training procedure (src/shooting.Recipe). usage: submit.sh bank | screen | heldout | rescore | confirm
# Budget of every run: 48,000 training noises (batch 32 x 1500, 64 x 750, 128 x 375), from the Euler start, MMD.
# bank     SiT teacher bank of 10,000 + independent held-out bank of 2,000 (make_bank10k.py)
# screen   STAGE A, SiT NFE 4 and 6, seeds 123-124: S2 default (also averaged at EMA 0.8 and 0.99 on the same trajectory) and one factor at a
#          time; S4 and S2 + AFS at 0.5x and 2x learning rate (their 1x = converged_reruns). Scored by FID-10k on the validation noise.
# heldout  held-out MMD of every screen control and of the reused converged_reruns controls, in one job after the screen
# rescore  STAGE B default arm = the 36 converged_reruns controls (same code path and budget), scored once more on 50k samples so that FID, IS,
#          CLIP accuracy and precision / recall come from one sample set
# confirm  STAGE B combined arm: every Stage A pick together (screen/picks.json: batch 64, cosine, beta2 0.99, M 5,000, EMA 0.99; S2 + AFS at 0.5x learning
#          rate, S2 and S4 at 1x), seeds 123-125; FID-50k set, FID-10k (validation noise), held-out MMD. Builds the EDM2 bank of 5,000 first.
# Walls: SiT training 1.77 / 2.38 s per step of 32 (NFE 4 / 6), x1.35 above batch 32 (two-pass gradient); FID-10k ~4 min; x ~1.4.
set -e
what=$1; cd "$(dirname "$0")/../../.."; git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/hparam_tuning; OLD=$M/results/experiments/converged_reruns
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
mkdir -p $E/screen/{controls,scores,heldout} $E/confirm/{controls,scores,heldout} $E/logs
job() {  # name wall dependency command
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 ${3:+--dependency=$3} -J hp_$1 \
    --output=$E/logs/$1.log --error=$E/logs/$1.log --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4")
  echo "$1 $j $sha $what" | tee -a $E/jobs.txt
}
screen() {  # arm setting dependency wall4 wall6 flags
  local n s wall name c extra
  for n in 4 6; do for s in 123 124; do
    wall=$([ $n = 4 ] && echo $4 || echo $5); name=sit_${n}steps_mmd_$1_$2_seed$s; c=$E/screen/controls/$name
    job $name $wall "$3" "[ -f $c.json ] || $PY scripts/train.py --model sit --nfe $n --seed $s --grad-floor $6 --out $c.json; \
for f in $c.json $c*_ema*.json; do [ -f \$f ] && $PY scripts/evaluate.py --model sit --control \$f --noise val --count 10000 --no-dino --out $E/screen/scores/\$(basename \$f .json)_val10k.json; done; true"
  done; done
}
case $what in
bank) job bank10k 02:00:00 "" "$PY results/experiments/hparam_tuning/make_bank10k.py";;
screen)
  bank=$(awk '$1 == "bank10k" {j = $2} END {print j}' $E/jobs.txt)
  S2="--space S2_full_history"; S4="--space S4_unrestricted_causal"
  screen s2_freeendpoint default "" 01:30:00 01:55:00 "$S2 --ema-extra 0.8,0.99"
  screen s2_freeendpoint batch64 "" 01:45:00 02:10:00 "$S2 --batch 64 --steps 750"
  screen s2_freeendpoint batch128 "" 01:45:00 02:10:00 "$S2 --batch 128 --steps 375"
  for x in 0.5 2; do screen s2_freeendpoint lr${x}x "" 01:15:00 01:35:00 "$S2 --lr-scale $x"; done
  screen s2_freeendpoint cosine "" 01:15:00 01:35:00 "$S2 --schedule cosine"
  screen s2_freeendpoint beta2_0.99 "" 01:15:00 01:35:00 "$S2 --beta2 0.99"
  screen s2_freeendpoint clip "" 01:15:00 01:35:00 "$S2 --clip"
  for m in 5000 10000; do screen s2_freeendpoint bank$m afterok:$bank 01:15:00 01:35:00 "$S2 --bank-size $m"; done
  for x in 0.5 2; do screen s4 lr${x}x "" 01:15:00 01:35:00 "$S4 --lr-scale $x"; screen s2_afs lr${x}x "" 01:15:00 01:35:00 "--afs --lr-scale $x"; done;;
heldout)
  ids=$(awk '$4 == "screen" || $4 == "bank" {printf ":%s", $2}' $E/jobs.txt)
  job heldout_screen 01:15:00 afterany$ids "$PY results/experiments/hparam_tuning/heldout.py --model sit --out $E/screen/heldout --control $E/screen/controls/*.json; \
$PY results/experiments/hparam_tuning/heldout.py --model sit --out $E/screen/heldout --control $OLD/controls/sit_[46]steps_mmd_{s2_freeendpoint,s4,s2_afs}_seed*.json";;
rescore)
  for m in sit edm2; do for n in 4 6; do for a in s2_freeendpoint s4 s2_afs; do for s in 123 124 125; do
    name=${m}_${n}steps_mmd_${a}_seed$s
    job rescore_$name $([ $m = sit ] && echo 00:40:00 || echo 01:05:00) "" "$PY scripts/evaluate.py --model $m --control $OLD/controls/$name.json --out $E/confirm/scores/${name}_default_50k.json"
  done; done; done; done;;
confirm)
  job bank5k_edm2 02:30:00 "" "$PY results/experiments/hparam_tuning/make_bank5k_edm2.py"; bank=$j
  for m in sit edm2; do for n in 4 6; do for a in s2_freeendpoint s4 s2_afs; do for s in 123 124 125; do
    case $a in s2_freeendpoint) f="--space S2_full_history";; s4) f="--space S4_unrestricted_causal";; s2_afs) f="--afs --lr-scale 0.5";; esac
    case $m$n in sit4) wall=01:50:00;; sit6) wall=02:25:00;; edm24) wall=03:20:00;; edm26) wall=03:45:00;; esac
    name=${m}_${n}steps_mmd_${a}_combined_seed$s; c=$E/confirm/controls/$name.json
    job $name $wall "$([ $m = edm2 ] && echo afterok:$bank || true)" "[ -f $c ] || $PY scripts/train.py --model $m --nfe $n --seed $s $f --batch 64 --steps 750 --schedule cosine --beta2 0.99 \
--bank-size 5000 --ema 0.99 --grad-floor --out $c; $PY scripts/evaluate.py --model $m --control $c --out $E/confirm/scores/${name}_50k.json; \
$PY scripts/evaluate.py --model $m --control $c --noise val --count 10000 --no-dino --out $E/confirm/scores/${name}_val10k.json; \
$PY results/experiments/hparam_tuning/heldout.py --model $m --control $c --out $E/confirm/heldout"
  done; done; done; done;;
*) echo "usage: submit.sh bank | screen | heldout | rescore | confirm"; exit 1;;
esac
