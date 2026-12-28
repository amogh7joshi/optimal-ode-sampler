#!/bin/bash
# Directive F, RECOMPUTE list (rules.md): measurements at the trained recipe_v2 samplers, no training. From the worktree root after committing.
set -e
git diff --quiet HEAD || { echo "commit first"; exit 1; }
M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; E=$M/results/experiments/recompute_v2; C=$M/results/experiments/recipe_v2/controls
sha=$(git rev-parse --short HEAD); R=$M/.claude/run-snapshots/$sha; X=results/experiments; P=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -d $R ] || { git clone -q . $R; ln -s $M/data $R/data; ln -s $M/third_party $R/third_party; }
sub() { j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:h100:1 --cpus-per-task=8 --mem=16G -t $2 -J rc_$1 --output=$E/logs/$1.log --error=$E/logs/$1.log \
  --wrap "set -e; cd $R; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $3"); echo "$1 $j $sha" | tee -a $E/jobs.txt; }
for n in 3 4 5 6 8; do sub endpoint_sit_$n 01:30:00 "$P $X/recompute_v2/endpoint_gradient.py --model sit --nfe $n"; done
for n in 3 4 5 6; do sub endpoint_edm2_$n 02:30:00 "$P $X/recompute_v2/endpoint_gradient.py --model edm2 --nfe $n"; done
for arm in mmd_free mmd_fixed mse_free mse_fixed; do c=""
  for s in 123 124 125; do f=g1.375_N4_${arm}_s$s.json; c="$c $P scripts/analyze_control.py --model sit --control $E/c3_controls/$f --out $E/analysis/$f;"; done
  sub gradients_sit_4_$arm 01:30:00 "$c"
done
sub spectra_sit_4 01:00:00 "$P $X/recompute_v2/cross.py c3"
for m in sit edm2; do for n in 4 6; do for s in 123 124 125; do for e in free fixed; do
  c="$P $X/latent_conventions/prices.py --model $m --control $C/${m}_${n}steps_mmd_s2_${e}endpoint_seed$s.json --out $E/prices/${m}_${n}_${e}_$s.json"
  [ $e = free ] && c="$c; $P $X/relaxed_guidance/price.py --model $m --control $C/${m}_${n}steps_mmd_s2_freeendpoint_seed$s.json --out $E/guidance/${m}_${n}_$s.json"
  sub prices_${m}_${n}_${e}_$s 01:30:00 "$c"
done; done; done; done
