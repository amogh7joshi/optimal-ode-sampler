#!/bin/bash
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
FB=analytic/feedback
PYB=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
PY="$PYB -u $FB/scripts/fb.py"
ENVS="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4"
ALL=""
sub() {
  name=$1; wall=$2; dep=$3; shift 3
  j=$(sbatch --parsable -A fheide --gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes --job-name=$name --time=$wall ${dep:+--dependency=$dep} \
    --output=$FB/logs/$name.log --error=$FB/logs/$name.log --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $ENVS && $*")
  ALL="$ALL:$j"; echo $j
}
for n in 3 4 5; do
  S="--model edm --ctl s_mse_N$n --chunk 64 --mb 64"
  sub fb_edm${n}_g 00:30:00 "" "$PY --mode grads $S && $PY --mode opt $S --budget-s 600 --max-evals 40 && $PY --mode grads $S --at opt" >/dev/null
  sub fb_edm${n}_cl 00:30:00 "" "$PY --mode cl $S --arm open --iters 300 --eval-every 20 --budget-s 600 && $PY --mode cl $S --arm closed --iters 300 --eval-every 20 --budget-s 600" >/dev/null
  sub fb_edm${n}_or 00:25:00 "" "$PY --mode oracle $S --lr 0.03 --iters 40 --budget-s 1000" >/dev/null
done
for c in g1375c4_s_mse_N3 g1375c4_s_mse_N4 g1375c4_s_mse_N5 g1375c4_s_mmd_N4; do
  case $c in *mmd*) S="--model sit --ctl $c --obj mmd --chunk 16"; CL="--chunk 32 --mb 32";; *) S="--model sit --ctl $c --chunk 32"; CL="--mb 32";; esac
  sub fb_${c}_g 00:22:00 "" "$PY --mode grads $S" >/dev/null
  o=$(sub fb_${c}_opt 00:38:00 "" "$PY --mode opt $S --budget-s 1500 --max-evals 25")
  sub fb_${c}_g2 00:22:00 afterok:$o "$PY --mode grads $S --at opt" >/dev/null
  for arm in open closed; do sub fb_${c}_cl$arm 00:38:00 "" "$PY --mode cl $S $CL --arm $arm --iters 200 --eval-every 10 --budget-s 1200" >/dev/null; done
  case $c in *mmd*) ;; *) sub fb_${c}_or 00:38:00 "" "$PY --mode oracle $S --lim 256 --lr 0.03 --iters 30 --budget-s 1500" >/dev/null;; esac
done
M=$(sbatch --parsable -A fheide --mem=16G --cpus-per-task=4 --time=00:20:00 --job-name=fb_analyze --dependency=afterany$ALL \
  --output=$FB/logs/fb_analyze.log --error=$FB/logs/fb_analyze.log --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && $PYB -u $FB/scripts/fb_analyze.py")
echo "${ALL//:/ } $M" | tee $FB/jobids.txt
