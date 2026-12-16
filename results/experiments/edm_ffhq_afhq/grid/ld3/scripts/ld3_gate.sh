#!/bin/bash
# usage: ld3_gate.sh <ds>; <=10 min smoke of the official pipeline on this dataset: tiny teacher + 1+1 rounds, trained vs unlearned uni_pc FID on 2000 samples, training time
A=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
G=$A/edm_ffhq_afhq/grid/ld3; V=$A/edm_cifar/vendor/b2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTHONPATH=$V/pylib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ds=$1; CFG=$G/scripts/$ds.yml; T=/tmp/${SLURM_JOB_ID:-local}; mkdir -p $T; nlog=$G/runs/gate_${ds}_${SLURM_JOB_ID:-local}
cd $V/LD3
$PY gen_data.py --all_config $CFG --total_samples 12 --sampling_batch_size 6 --steps 20 --solver_name uni_pc --skip_type logSNR --save_pt --data_dir $T/d --low_gpu || exit 1
$PY main.py --all_config $CFG --data_dir $(dirname $(find $T/d -name "*.pt" | head -1)) --num_train 6 --num_valid 6 --main_train_batch_size 2 --main_valid_batch_size 6 --solver_name uni_pc --steps 6 --training_rounds_v1 1 --training_rounds_v2 1 --log_path $nlog || exit 1
d=$(ls -d $nlog/*/ | head -1); grep "Training time" ${d}log.txt
echo GATE learned-smoke-trained; $PY compute_fid.py --all_config $CFG --total_samples 2000 --sampling_batch_size 100 --steps 6 --skip_type edm --solver_name uni_pc --learn --load_from ${d}best_v2.pt 2>&1 | grep "FID EDM"
echo GATE unlearned-logSNR-uni_pc; $PY compute_fid.py --all_config $CFG --total_samples 2000 --sampling_batch_size 100 --steps 6 --skip_type logSNR --solver_name uni_pc 2>&1 | grep "FID EDM"
echo GATE unlearned-edm-uni_pc; $PY compute_fid.py --all_config $CFG --total_samples 2000 --sampling_batch_size 100 --steps 6 --skip_type edm --solver_name uni_pc 2>&1 | grep "FID EDM"
