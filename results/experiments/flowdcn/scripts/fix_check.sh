cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
F=flowdcn
$PY -u $F/scripts/gen_arm_fdcn.py --arm ctl_bez_fdcn_N5 --shard 0 --shard-size 8 --batch 8
$PY -u $F/scripts/dss_search.py --n 5 --budget-s 90 --name dss_fixcheck_N5 --eq-n 32
$PY -u $F/scripts/dss_search.py --n 3 --budget-s 60 --name dss_fixcheck_N3 --eq-n 32
