#!/bin/bash
# Directive G STEP 2 (SiT CFG 1.375, NFE 4 / 6, seeds 123-125). Per seed, warm started from the matched S2 control
# (cfg_ablation g1.375_N<n>_mmd_free_s<seed>, 30-min budget = the backbone default, as S2), same seed / calib split / Adam / EMA:
#   relaxed   : train.py --init S2 --relax-guidance (method_version s2_relaxed_guidance_v1)
#   continued : train.py --init S2 (S2 trained for the same extra budget; control arm for the warm start, not in the gate)
# then (afterok) FID-10k on the val noise (evaluate.py --noise val --no-dino) and the held-out objective (heldout.py, test[:1000]).
# The matched S2 control gets its held-out objective here; its FID-10k is STEP 0's fid10k_s2 (same sampler, same noise).
set -e
W=$(pwd); M=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler; O=$M/results/experiments/relaxed_guidance
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; E=results/experiments/relaxed_guidance
mkdir -p $O/logs $O/controls $O/scores
sub() { sbatch --parsable -A fheide -J "$1" -t "$2" --cpus-per-task=8 --mem=16G --gres=gpu:1 --output=$O/logs/$1.log --error=$O/logs/$1.log ${3:+--dependency=afterok:$3 --kill-on-invalid-dep=yes} --wrap "set -e; cd $W; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $4"; }
score() { echo "$PY scripts/evaluate.py --model sit_cfg1.375 --control $O/controls/$1.json --noise val --count 10000 --no-dino --out $O/scores/$1_val10k.json; $PY $E/heldout.py --model sit_cfg1.375 --control $O/controls/$1.json --out $O/scores/$1_heldout.json"; }
for n in 4 6; do for s in 123 124 125; do
  S2=$M/results/experiments/cfg_ablation/controls/g1.375_N${n}_mmd_free_s$s.json
  j=$(sub g_heldout_s2_N${n}_s$s 20 "" "$PY $E/heldout.py --model sit_cfg1.375 --control $S2 --out $O/scores/sit_${n}steps_mmd_s2_freeendpoint_seed${s}_heldout.json"); echo "g_heldout_s2_N${n}_s$s $j"
  for arm in relaxedguidance continued; do
    name=sit_${n}steps_mmd_s2_freeendpoint_${arm}_seed$s
    flag=$([ $arm = relaxedguidance ] && echo --relax-guidance || true)
    t=$(sub g_train_${arm}_N${n}_s$s 45 "" "$PY scripts/train.py --model sit_cfg1.375 --nfe $n --seed $s --init $S2 $flag --out $O/controls/$name.json"); echo "g_train_${arm}_N${n}_s$s $t"
    e=$(sub g_eval_${arm}_N${n}_s$s 25 $t "$(score $name)"); echo "g_eval_${arm}_N${n}_s$s $e"
  done
done; done
