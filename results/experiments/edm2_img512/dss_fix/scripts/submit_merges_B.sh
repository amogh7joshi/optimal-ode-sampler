#!/bin/bash
# the 3 budget-B merge jobs (N4-6) that hit QOSMaxSubmitJobPerUserLimit at first submission; run once the queue has room
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
declare -A EV=([4]=5352484:5352485 [5]=5352486:5352487 [6]=5352488:5352489)
for n in 4 5 6; do
  f=""; for i in 0 1; do f="$f $X/feats/dssfix_B_N${n}_s$i.npz"; done
  lg=$X/dss_fix/logs/m_dssfix_B_N${n}.log
  sbatch --parsable -A fheide --mem=24G --cpus-per-task=8 -t 01:05:00 -J m_dssfix_B_$n --dependency=afterok:${EV[$n]} --output=$lg --error=$lg --wrap="$PY -I $X/scripts/learned_edm2.py merge --method dssfix --budget B --nfe $n --feats $f"
done
