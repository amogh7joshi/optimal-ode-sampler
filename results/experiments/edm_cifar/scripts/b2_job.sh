#!/bin/bash
# usage: b2_job.sh "<cell cmd>" "<cell cmd>" ...
source /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/scripts/b2_lib.sh
for c in "$@"; do echo "=== $c"; date +%T; eval "$c"; done
