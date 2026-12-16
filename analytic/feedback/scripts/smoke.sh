#!/bin/bash
set -e
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4
PY="/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u analytic/feedback/scripts/fb.py"
T0=$SECONDS
$PY --mode check --model edm --ctl s_mse_N3 --lim 32 --chunk 32; echo "T $((SECONDS-T0))"
S="--model edm --ctl s_mse_N3 --tag-suffix _smoke --lim 48 --chunk 16 --mb 16"
$PY --mode grads $S; $PY --mode opt $S --max-evals 3; $PY --mode cl $S --arm closed --iters 3 --eval-every 2; $PY --mode cl $S --arm open --iters 3 --eval-every 2; $PY --mode oracle $S --lim 16 --iters 2; echo "T $((SECONDS-T0))"
$PY --mode check --model sit --ctl g1375c4_s_mmd_N4 --obj mmd --lim 16 --chunk 16; echo "T $((SECONDS-T0))"
$PY --mode cl --model sit --ctl g1375c4_s_mmd_N4 --obj mmd --tag-suffix _smoke --lim 32 --chunk 16 --mb 16 --arm closed --iters 2 --eval-every 1; echo "T $((SECONDS-T0))"
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u analytic/feedback/scripts/fb_analyze.py _smoke; echo "T $((SECONDS-T0))"
