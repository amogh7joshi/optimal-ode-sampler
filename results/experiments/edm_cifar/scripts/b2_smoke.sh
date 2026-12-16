#!/bin/bash
# usage: b2_smoke.sh "<cell cmd>" ... ; 1000-image smoke
export RES=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/b2_smoke_results.jsonl N=${N:-2000} NTRAIN=${NTRAIN:-20} NT=${NT:-4} R1=1 R2=1
source /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/scripts/b2_lib.sh
for c in "$@"; do echo "=== $c"; s=$(date +%s); (eval "$c") 2>&1 | grep -v -E "ProcessGroupNCCL|Warning" | tail -25; echo "SECONDS $c $(( $(date +%s)-s ))"; done
