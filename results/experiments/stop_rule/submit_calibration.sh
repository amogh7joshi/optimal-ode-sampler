#!/bin/bash
# Directive T 2b: stopping-rule calibration. S2 under MMD (free endpoint), SiT and EDM2, NFE 4 and 6, seeds 123-125, from the
# Euler start, fast defaults (method version T1). One run per seed with c = 1 (strictest); the first triggers of c = 2 and 1.5
# save the running average (<out>_c2.json, <out>_c1.5.json). Check every 200 steps (a check = 256 val noises, ~8 steps' work, ~4%).
# Safety cap: SiT 5000, EDM2 3000 steps (old wall-clock runs: 887 / 448 steps); a capped run is NOT CONVERGED.
# Then per snapshot: FID-10k (val noise, fast eval) and held-out MMD (test[:1000], OC_FAST=0: the precise path, as the old held-out numbers). Walls: SiT 5000 x 1.1 s + checks + evals ~ 1:50 -> 2:45;
# EDM2 3000 x 2.9 s ~ 2:35 -> 4:00. mem 64G (SiT peak 43 GB GPU; host RAM for compile).
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/stop_rule; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
mkdir -p $E/logs $E/controls $E/scores $E/heldout
for m in sit edm2; do for n in 4 6; do for s in 123 124 125; do
  cap=$([ $m = sit ] && echo 5000 || echo 3000); wall=$([ $m = sit ] && echo 02:45:00 || echo 04:00:00)
  name=${m}_${n}steps_mmd_s2_freeendpoint_stopc1_seed$s; ctl=$E/controls/$name.json; stem=$E/controls/$name
  evals=""
  for v in "" _c2 _c1.5; do
    evals="$evals [ -f ${stem}$v.json ] && $PY scripts/evaluate.py --model $m --control ${stem}$v.json --noise val --count 10000 --no-dino --out $E/scores/${name}${v}_val10k.json; \
[ -f ${stem}$v.json ] && OC_FAST=0 $PY results/experiments/latent_conventions/heldout.py --model $m --control ${stem}$v.json --out $E/heldout/${name}${v}.json;"
  done
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G -t $wall -J st_$name \
      --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model $m --nfe $n --seed $s --space S2_full_history --objective mmd --stop-c 1 --stop-record 2,1.5 --stop-every 200 --steps $cap --out $ctl; \
$evals true")
  echo "$name $j" >> $E/jobs.txt
done; done; done
cat $E/jobs.txt
