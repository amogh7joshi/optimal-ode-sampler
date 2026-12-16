cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 600 /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -u sit_xl2/distribution/scripts/design_arm.py --lam 1 --mb 8 --smoke
