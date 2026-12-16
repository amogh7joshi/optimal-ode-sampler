#!/bin/bash
# usage: bash sit_xl2/protocol_audit/scripts/submit.sh ; from the repo root
O=sit_xl2/protocol_audit
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$O/logs/$name.log --error=$O/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=96G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $O/scripts/$*"
}
ALL=""
for s in 0 1 2 3 4; do j=$(sub pa_shard$s "" gen_shard.py --shard $s); ALL="$ALL${ALL:+:}$j"; done
R=$(sub pa_refconv "" ref_convergence.py)
A=$(sub pa_assemble afterok:$ALL assemble.py)
echo "$ALL:$R:$A" | tr ':' ','
