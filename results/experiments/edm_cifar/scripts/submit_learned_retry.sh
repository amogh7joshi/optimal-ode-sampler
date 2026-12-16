#!/bin/bash
# resubmits cells that died on a torch.distributed port clash (MASTER_PORT now per job in b2_lib.sh); prints job ids
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
sub() {
  n=$1; w=$2; shift 2
  sbatch -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 -t $w --parsable -J b2_$n --output=$E/logs/b2_$n.log --error=$E/logs/b2_$n.log $E/scripts/b2_job.sh "$@"
}
sub gas_gas_r 00:21:00 "gas_cell GAS 4" "gas_cell GAS 6" "gas_cell GAS 8" "gas_cell GAS 10"
sub amed_a_r 00:06:00 "amed_cell 00002-cifar10-5-7-amed-heun-1-uni1.0-afs 7 AMED-Solver"
sub gits_a_r 00:13:00 "gits_cell 4" "gits_cell 5" "gits_cell 6"
sub dpmv3_r 00:12:00 "dpmv3_cell 8" "dpmv3_cell 10"
