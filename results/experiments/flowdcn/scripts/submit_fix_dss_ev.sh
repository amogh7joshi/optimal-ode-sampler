F=flowdcn
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=sit_xl2/scripts:sit_xl2/bench/scripts"
declare -A TL=([3]=00:24:00 [4]=00:25:00 [5]=00:26:00 [6]=00:28:00 [8]=00:30:00 [10]=00:32:00)
declare -A SJ=([3]=5336648 [4]=5336659 [5]=5336670 [6]=5336681 [8]=5336692 [10]=5336703)
for n in 3 4 5 6 8 10; do for s in 0 1 2 3 4; do name=fdcn_dss_fdcn_N${n}_$s
  sbatch --parsable --dependency=afterok:${SJ[$n]} --job-name=$name --output=$F/logs/$name.log --error=$F/logs/$name.log --time=${TL[$n]} -A fheide --gres=gpu:1 --mem=64G --exclude=tiger-g06c1g4 --cpus-per-task=8 --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $PY -u $F/scripts/gen_arm_fdcn.py --arm ctl_dss_fdcn_N$n --shard $s --adm"
done; done
