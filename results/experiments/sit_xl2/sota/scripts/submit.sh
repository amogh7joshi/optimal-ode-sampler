#!/bin/bash
# usage: bash submit.sh ; submits MSE, FID and assemble jobs from the repo root (run only after gate.json passed)
S=sit_xl2
O=$S/sota
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
sub() {
  name=$1; dep=$2; shift 2
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  sbatch --parsable $depflag --job-name=$name --output=$O/logs/$name.log --error=$O/logs/$name.log --time=01:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 \
    --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 \
    --wrap="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && $PY -u $O/scripts/$*"
}
ALL=""
for m in dpmpp2m dpmpp3m unipc2 unipc3 dpmpp2m_shift3; do
  j=$(sub sota_mse_$m "" eval_mse.py --method $m); ALL=$ALL:$j
  for n in 5 10 20; do j=$(sub sota_fid_${m}_$n "" fid_sota.py --method $m --n $n); ALL=$ALL:$j; done
done
F=$(sub sota_assemble afterany${ALL} assemble_sota.py)
echo "assemble=$F all=${ALL#:}"
