#!/bin/bash
# DDIM-init equivalence check, then a 90 s design smoke (deleted after); from the repo root.
R=dit_xl2
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
$PY -u $R/ours/scripts/check_ddim_init.py && $PY -u $R/ours/scripts/design_dit.py --name smoke_tmp --n 3 --budget-s 90 --val-every-s 40 --n-calib 64 --n-val 32 --variants && rm -f $R/ours/controls/smoke_tmp*.json $R/ours/controls/check_ddim_N*.json
