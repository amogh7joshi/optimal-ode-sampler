#!/bin/bash
# Directive B STEP 3 (only after predictions.md has the STEP 2 section): each convention freed alone from the S2 tableau, MMD,
# from the S2 Euler start (not warm-started), same budget and optimizer as the matched S2 runs (endpoint study A1: SiT 30 min,
# EDM2 25 min). levels / consistency / x0_scale: train.py --relax; afs: train.py --afs (tableau path = S2 coordinates plus one
# analytical stage). Endpoint: the existing A2 (fixed) -> A1 (free) pairs. Then FID-10k (val noise) and held-out objective.
# Wall 1:00 from the endpoint study (train 26-31 min + FID-10k ~4 min + held-out ~2 min) x1.5; mem 12G (MaxRSS <= 5.8G x2).
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/latent_conventions; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
grep -q "^## STEP 2 predictions" $E/predictions.md || { echo "predictions.md has no STEP 2 section"; exit 1; }
for m in sit edm2; do for n in 4 6; do for s in 123 124 125; do for r in levels consistency x0_scale afs; do
  name=${m}_${n}steps_mmd_s2_relax${r//_/}_seed$s; ctl=$E/controls/$name.json
  if [ $r = afs ]; then flag="--afs"; else flag="--relax $r"; fi
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=12G -t 01:00:00 -J lc_$name \
      --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model $m --nfe $n --seed $s $flag --out $ctl; \
$PY scripts/evaluate.py --model $m --control $ctl --noise val --count 10000 --no-dino --out $E/scores/${name}_val10k.json; \
$PY results/experiments/latent_conventions/heldout.py --model $m --control $ctl --out $E/relax/${name}_heldout.json")
  echo "$name $j" >> $E/jobs.txt
done; done; done; done
# held-out objective of the S2 bases (A1 free, A2 fixed) with the same script
for m in sit edm2; do
  cmds=""; for n in 4 6; do for s in 123 124 125; do for arm in A1 A2; do
    cmds="$cmds $PY results/experiments/latent_conventions/heldout.py --model $m --control $M/results/experiments/endpoint/controls/${m}_N${n}_s${s}_$arm.json --out $E/relax/base_${m}_N${n}_s${s}_${arm}_heldout.json;"
  done; done; done
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=12G -t 01:00:00 -J lc_base_heldout_$m \
      --output=$E/logs/base_heldout_$m.log --error=$E/logs/base_heldout_$m.log --wrap "set -e; cd $WT; $cmds")
  echo "base_heldout_$m $j" >> $E/jobs.txt
done
grep -c "relax\|base_heldout" $E/jobs.txt
