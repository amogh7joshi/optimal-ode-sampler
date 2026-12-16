#!/bin/bash
# Overnight directive runner: one GPU job per config = train_relaxed (warm start) -> FID-10k (val noise 9000000+) of the final
# point and of every checkpoint. Measured: 5,800 steps ~25 min on H100 (0.26 s/step), FID-10k ~0.5 min -> wall 0:50, 8G.
# usage: bash submit.sh NAME WALL "train_relaxed flags" [checkpoints]
O=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight
CODE=/scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
name=$1 wall=$2 flags=$3 ck=$4 model=$(echo "$3" | sed -n 's/.*--model \([^ ]*\).*/\1/p')
{
  echo "#!/bin/bash"
  echo "#SBATCH -A fheide"; echo "#SBATCH --nice=0"; echo "#SBATCH --gres=gpu:1"; echo "#SBATCH --cpus-per-task=4"; echo "#SBATCH --mem=8G"
  echo "#SBATCH -t $wall"; echo "#SBATCH -J on_$name"; echo "#SBATCH --output=$O/logs/$name.log"; echo "#SBATCH --error=$O/logs/$name.log"
  echo "set -e; cd $CODE; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
  echo "[ -f $O/controls/$name.json ] || \$PY experiment/train_relaxed.py $flags ${ck:+--checkpoints $ck} --out $O/controls/$name.json"
  echo "\$PY scripts/evaluate.py --model $model --control $O/controls/$name.json --count 10000 --noise val --no-dino --out $O/scores/${name}_val10k.json"
  for c in ${ck//,/ }; do
    echo "\$PY scripts/evaluate.py --model $model --control $O/controls/${name}_step$c.json --count 10000 --noise val --no-dino --out $O/scores/${name}_step${c}_val10k.json"
  done
} > $O/sbatch_$name.sbatch
echo "$name $(sbatch --parsable $O/sbatch_$name.sbatch)" | tee -a $O/jobs.txt
