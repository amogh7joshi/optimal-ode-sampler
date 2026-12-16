# Default-behaviour byte-identity of train.py / evaluate.py / endpoint_sensitivity.py: _before/ vs current, toys on CPU.
# Run from the repo root: bash results/experiments/cfg_ablation/checks/toy/defaults.sh
set -e
# needs temporary links _before/data and _before/third_party -> repo data, third_party (removed after the run)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
B=results/experiments/cfg_ablation/_before
D=results/experiments/cfg_ablation/checks/toy/defaults
mkdir -p $D
for m in toy_moons_flow toy_moons_diffusion; do
  for arm in "tab:" "s2:--space S2_full_history" "s2fix:--space S2_full_history --fixed-endpoint" "s1fix:--space S1_restricted_history --fixed-endpoint" "s3:--space S3_unrestricted_weights"; do
    tag=${arm%%:*}; flags=${arm#*:}
    for v in before now; do
      S=scripts; [ $v = before ] && S=$B/scripts
      $PY $S/train.py --model $m --nfe 4 --seed 123 --steps 5 $flags --out $D/${m}_${tag}_$v.json > /dev/null
    done
    cmp $D/${m}_${tag}_before.json $D/${m}_${tag}_now.json && echo "train $m $tag identical"
  done
  for v in before now; do
    S=scripts; [ $v = before ] && S=$B/scripts
    $PY $S/evaluate.py --model $m --control $D/${m}_s2_now.json --count 20000 --out $D/${m}_eval_$v.json > /dev/null
    $PY $S/endpoint_sensitivity.py --model $m --control $D/${m}_s2fix_now.json --n 256 --fd 0.01 --out $D/${m}_sens_$v.json > /dev/null
  done
  $PY -c "import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:3]); [d.pop('seconds') for d in (a,b)]; assert a==b, (a,b); print('evaluate', sys.argv[3], 'identical up to seconds')" $D/${m}_eval_before.json $D/${m}_eval_now.json $m
  $PY -c "import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:3]); [d.pop('seconds') for d in (a,b)]; assert a==b; print('endpoint_sensitivity', sys.argv[3], 'identical up to seconds')" $D/${m}_sens_before.json $D/${m}_sens_now.json $m
done
