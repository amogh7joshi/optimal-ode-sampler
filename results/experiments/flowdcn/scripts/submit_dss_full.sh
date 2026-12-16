F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts"
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
for n in 3 4 5 6 8 10; do name=fdcn_dssfull_search_N$n
  sj=$(sbatch --parsable --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=13:00:00 -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $PY -u $F/scripts/dss_search.py --n $n --batch 4 --max-iters 12500 --budget-s 1000000 --ckpt $F/ckpt_dssfull/N$n.pt --name dss_full_fdcn_N$n")
  echo -n "$sj "
  for s in 0 1 2 3 4; do en=fdcn_dss_full_fdcn_N${n}_$s
    sbatch --parsable --dependency=afterok:$sj --job-name=$en --output=$F/logs/$en.log --error=$F/logs/$en.log --time=${TL[$n]} -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $PY -u $F/scripts/gen_arm_fdcn.py --arm ctl_dss_full_fdcn_N$n --shard $s --adm" | tr '\n' ' '
  done
done; echo
