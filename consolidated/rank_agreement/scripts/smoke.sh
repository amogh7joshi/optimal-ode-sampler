cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for m in cifar ffhq afhq sit flowdcn edm2; do echo "=== $m"; /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I -u consolidated/rank_agreement/scripts/ra_run.py --model $m --n 100 --limit-items 1 --out consolidated/rank_agreement/smoke 2>&1 | grep -v Warning | tail -6; done
