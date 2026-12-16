#!/bin/bash
# todo_closeout GPU jobs (run from this worktree's root; outputs go to the main checkout).
# C5: SiT NFE 4, S2 (free endpoint) and S4 under the BNS loss (--objective log_mse), seeds 123-125: train (30-min budget, as the
#     CFG-study S2 / S4 runs) -> FID-50k + FD-DINOv2. Wall 1:15 from measured cfg_ablation part D (train 30 + eval 16.5 min) x1.5;
#     --mem 12G from MaxRSS 5.8G x2.
# C4: precision / recall on DINOv2-L, 12 controls per job (free / fixed endpoint); ~10k samples each (~3.3 min at the measured
#     50k eval rate) -> ~45 min, wall 1:15; mem 16G (10k reference images in RAM).
set -e
WT=$(cd "$(dirname "$0")/../../.." && pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
E=$M/results/experiments/todo_closeout; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
mkdir -p $E/logs $E/controls $E/scores
: > $E/jobs.txt
for s in 123 124 125; do for sp in S2_full_history S4_unrestricted_causal; do
  if [ $sp = S2_full_history ]; then name=sit_4steps_bnsloss_s2_freeendpoint_seed$s; else name=sit_4steps_bnsloss_s4_seed$s; fi
  ctl=$E/controls/$name.json
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=12G -t 01:15:00 -J tc_$name \
      --output=$E/logs/$name.log --error=$E/logs/$name.log --wrap "set -e; cd $WT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
[ -f $ctl ] || $PY scripts/train.py --model sit_cfg1.375 --nfe 4 --seed $s --space $sp --objective log_mse --out $ctl; \
$PY scripts/evaluate.py --model sit_cfg1.375 --control $ctl --out $E/scores/${name}_50k.json")
  echo "$name $j" >> $E/jobs.txt
done; done
for ep in free fixed; do
  j=$(sbatch --parsable -A fheide --nice=0 --gres=gpu:1 --cpus-per-task=8 --mem=16G -t 01:15:00 -J tc_c4_$ep \
      --output=$E/logs/c4_$ep.log --error=$E/logs/c4_$ep.log --wrap "set -e; cd $WT; $PY results/experiments/todo_closeout/c4_precision_recall.py --endpoint $ep")
  echo "c4_$ep $j" >> $E/jobs.txt
done
cat $E/jobs.txt
