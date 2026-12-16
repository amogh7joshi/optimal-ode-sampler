#!/bin/bash
# One dataset: prep teacher pools, run the grid (20 parallel procs, 1 thread each), final eval. Usage: diag_ds.sh DS
set -u; export DS=$1; cd "$(dirname "$0")"; mkdir -p $DS/diag/out
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -W ignore diag.py prep || exit 1
python3 -W ignore -c "
import os;os.environ['DS']='$DS'
import diag
c=list(diag.grid()); c.sort(key=lambda k:-(('it5000' in k)*2+('bs2048' in k)))
print('\n'.join(f'{m} {k}' for k in c for m in ('flow','diffusion')))" 2>/dev/null | grep -E '^(flow|diffusion) ' > $DS/diag/jobs.txt
xargs -P 20 -L 1 bash -c '[ -f '$DS'/diag/val_$0_$1.json ] || python3 -W ignore diag.py cfg $0 $1 || echo FAILED $0 $1' < $DS/diag/jobs.txt
[ -f $DS/diag/gas_check.txt ] || (python3 -W ignore gas_check.py > $DS/diag/gas_check.txt 2>&1)
[ "${CELLS_ONLY:-0}" = 1 ] && exit 0
OMP_NUM_THREADS=1 python3 -W ignore diag.py final
echo done $DS
