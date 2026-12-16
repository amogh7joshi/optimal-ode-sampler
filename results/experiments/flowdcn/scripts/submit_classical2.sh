#!/bin/bash
# usage: bash flowdcn/scripts/submit_classical2.sh ; from the repo root
# remaining classical arms on FlowDCN (after the Euler-250 gate passed: FID 2.031 vs README 2.01): ab2, ab3, unipc3, dpmpp2m (uniform t) at NFE 3-10, heun at even NFE; 5 x 10k shards, --adm.
F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; tl=$2; shift 2
  sbatch --parsable --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=$tl -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts && $PY -u $F/scripts/gen_arm_fdcn.py $*"
}
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
for n in 3 4 5 6 8 10; do
  arms="ab2 ab3 unipc3 dpmpp2m"; [ $((n % 2)) -eq 0 ] && arms="$arms heun"
  for a in $arms; do for s in 0 1 2 3 4; do echo -n "$(sub fdcn_${a}_N${n}_$s ${TL[$n]} --arm ${a}_N$n --shard $s --adm) "; done; done
done
echo
