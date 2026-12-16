#!/bin/bash
# submits all B2 learned-solver jobs; prints job ids
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
sub() { # name wall cells...
  n=$1; w=$2; shift 2
  sbatch -A fheide --gres=gpu:1 --mem=32G --cpus-per-task=8 --exclude=tiger-g06c1g4 -t $w --parsable -J b2_$n --output=$E/logs/b2_$n.log --error=$E/logs/b2_$n.log $E/scripts/b2_job.sh "$@"
}
sub gas_gs 00:50:00 "gas_cell GS 4" "gas_cell GS 6" "gas_cell GS 8" "gas_cell GS 10"
sub gas_gas 00:50:00 "gas_cell GAS 4" "gas_cell GAS 6" "gas_cell GAS 8" "gas_cell GAS 10"
sub amed_a 00:45:00 "amed_cell 00000-cifar10-3-3-amed-dpm-1-uni1.0-afs 3 AMED-Solver" "amed_cell 00001-cifar10-4-5-amed-heun-1-uni1.0-afs 5 AMED-Solver" "amed_cell 00002-cifar10-5-7-amed-heun-1-uni1.0-afs 7 AMED-Solver" "amed_cell 00003-cifar10-6-9-amed-heun-1-uni1.0-afs 9 AMED-Solver"
sub amed_p 00:45:00 "amed_cell 00004-cifar10-3-3-ipndm-ipndm-2-poly7.0-afs 3 AMED-Plugin-iPNDM" "amed_cell 00005-cifar10-4-5-ipndm-ipndm-2-poly7.0-afs 5 AMED-Plugin-iPNDM" "amed_cell 00006-cifar10-5-7-ipndm-ipndm-2-poly7.0-afs 7 AMED-Plugin-iPNDM" "amed_cell 00007-cifar10-6-9-ipndm-ipndm-2-poly7.0-afs 9 AMED-Plugin-iPNDM"
sub dpmv3_a 00:45:00 "dpmv3_cell 5" "dpmv3_cell 6" "dpmv3_cell 8"
sub dpmv3_b 00:45:00 "dpmv3_cell 10" "dpmv3_cell 15" "dpmv3_cell 20"
sub gits_a 00:45:00 "gits_cell 4" "gits_cell 5" "gits_cell 6"
sub gits_b 00:45:00 "gits_cell 8" "gits_cell 10"
for k in 4 5 6 8 10; do sub ld3_$k 00:45:00 "ld3_cell $k"; done
for k in 4 5 6 8 10; do sub bez_$k 00:55:00 "bez_cell $k"; done
