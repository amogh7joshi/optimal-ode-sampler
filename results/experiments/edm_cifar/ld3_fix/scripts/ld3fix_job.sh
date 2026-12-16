#!/bin/bash
# usage: ld3fix_job.sh <arm> <nfe...>; arm A = logSNR teacher only; arm B = A + official script_edm training batch 2 / valid batch 25
source /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/scripts/b2_lib.sh
arm=$1; shift
if [ $arm = A ]; then TB=1; VB=10; else TB=2; VB=25; fi
for k in "$@"; do
  cd $V/LD3; rm -rf $T/d; nlog=$V/runs/j${SLURM_JOB_ID:-local}/ld3fix${arm}_nfe$k
  $PY gen_data.py --all_config configs/cifar10.yml --total_samples 100 --sampling_batch_size 10 --steps 20 --solver_name uni_pc --skip_type logSNR --save_pt --data_dir $T/d --low_gpu
  $PY main.py --all_config configs/cifar10.yml --data_dir $(dirname $(find $T/d -name "*.pt" | head -1)) --num_train 50 --num_valid 50 --main_train_batch_size $TB --main_valid_batch_size $VB --solver_name uni_pc --training_rounds_v1 2 --training_rounds_v2 5 --steps $k --log_path $nlog
  d=$(ls -d $nlog/*/ | head -1)
  $PY compute_fid.py --all_config configs/cifar10.yml --total_samples $N --sampling_batch_size 150 --steps $k --skip_type edm --solver_name uni_pc --learn --load_from ${d}best_v2.pt > $T/fid.txt 2>&1; tail -5 $T/fid.txt
  rec --method LD3_fix --nfe $k --seeds "torch.randn seed 0 (own loop)" --schedule learned --afs false --code vinhsuhi/LD3 --source ours --fidfile $T/fid.txt --notes "arm $arm: uni_pc bh1 order3, teacher uni_pc NFE20 logSNR (official script_edm), 50 train/50 valid, rounds 2+5, train bs $TB valid bs $VB; official compute_fid.py"
  rm -rf $T/d
done
