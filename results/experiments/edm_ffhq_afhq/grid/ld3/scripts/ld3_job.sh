#!/bin/bash
# usage: ld3_job.sh <ds> <nfe> <seed>; official LD3 (script_edm.sh recipe, train bs 2 / valid bs 25, LogSNR NFE20 teacher, 100 samples) on EDM FFHQ-64 / AFHQv2-64
A=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
G=$A/edm_ffhq_afhq/grid/ld3; V=$A/edm_cifar/vendor/b2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTHONPATH=$V/pylib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ds=$1; k=$2; sd=$3; CFG=$G/scripts/$ds.yml; T=/tmp/${SLURM_JOB_ID:-local}; mkdir -p $T
cd $V/LD3; nlog=$G/runs/j${SLURM_JOB_ID:-local}/${ds}_nfe${k}_s$sd
$PY gen_data.py --all_config $CFG --total_samples 100 --sampling_batch_size 10 --steps 20 --solver_name uni_pc --skip_type logSNR --save_pt --data_dir $T/d --low_gpu || exit 1
$PY main.py --all_config $CFG --data_dir $(dirname $(find $T/d -name "*.pt" | head -1)) --num_train 50 --num_valid 50 --solver_name uni_pc --steps $k --seed $sd --training_rounds_v1 2 --training_rounds_v2 5 --log_path $nlog || exit 1
d=$(ls -d $nlog/*/ | head -1)
$PY compute_fid.py --all_config $CFG --total_samples 50000 --sampling_batch_size 150 --steps $k --skip_type edm --solver_name uni_pc --learn --load_from ${d}best_v2.pt > $T/fid.txt 2>&1; tail -5 $T/fid.txt
$PY $G/scripts/grid_rec.py --out $A/edm_ffhq_afhq/results.jsonl --dataset $ds --method LD3 --nfe $k --seeds "train seed $sd; eval sampling_seed 0 (own loop)" --schedule learned --code vinhsuhi/LD3 --fidfile $T/fid.txt --notes "grid P: official recipe (script_edm: uni_pc bh1 order3, teacher uni_pc NFE20 logSNR 100 samples, 50 train/50 valid, rounds 2+5, train bs 2 valid bs 25, LPIPS, config lrs); last iterate = best_v2.pt of official trainer; official compute_fid.py; train seed $sd of 3"
