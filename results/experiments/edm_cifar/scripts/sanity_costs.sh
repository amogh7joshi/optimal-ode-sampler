#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:10:00
#SBATCH --job-name=oc_b5_sanity
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/b5_sanity.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/b5_sanity.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E=edm_cifar
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
O=/tmp/b5s_$SLURM_JOB_ID
SECONDS=0
$PY $E/scripts/sanity_costs.py --part equal 2>&1 | grep -v Warn
echo "T equal ${SECONDS}s"
D="$PY $E/scripts/design_edm.py --out-dir $O"
$D --name s_ddim_mse_N4 --n 4 --init ddim --objective mse --budget-s 60 2>&1 | grep -v -i warn | head -8
echo "REFERENCE start (live ddim_mse_N4):"; grep -m 7 "init val\|it=" $E/logs/ours_ddim_mse_N4.log
echo "T base ${SECONDS}s"
$D --name s_f4_r1w_mse_N4 --n 4 --init dpm3m --family dss --xi --objective mse --run-cost r1 --costate --costate-every 20 --budget-s 40 2>&1 | grep -v -i warn
echo "T f4r1w ${SECONDS}s"
$D --name s_b3_r1_mmd_N6 --n 6 --init dpm2m --objective mmd --run-cost r1 --budget-s 40 2>&1 | grep -v -i warn
echo "T r1mmd6 ${SECONDS}s"
$D --name s_f4_r2_mmd_N6 --n 6 --init dpm3m --family dss --xi --objective mmd --run-cost r2 --lam-run-select s_f4_r1w_mse_N4,s_b3_r1_mmd_N6 --budget-s 40 2>&1 | grep -v -i warn
echo "T r2mmd6 ${SECONDS}s"
$PY $E/scripts/sanity_costs.py --part fid --ctl-dir $O 2>&1 | grep -v Warn
echo "T total ${SECONDS}s"
rm -rf $O
