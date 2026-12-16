#!/bin/bash
# Submit every arm of the pixel-gap program: one job per (dataset, arm, N, seed) = train (fixed steps) -> FID-50k + FD-DINOv2
# (seeds 0-49999) -> FID-10k (val noise) of any checkpoints -> first-step sensitivity for base N4. Code: the pixel-gap worktree copy.
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap
CODE=/scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
K=5800; K10=58000
sub() {  # ds arm nfe seed wall "train flags" [checkpoints]
  local ds=$1 arm=$2 n=$3 s=$4 wall=$5 flags=$6 ck=$7 name=${1}_${2}_N${3}_s${4}
  local ctl=$E/controls/$name.json
  {
    echo "#!/bin/bash"
    echo "#SBATCH -A fheide"; echo "#SBATCH --nice=0"; echo "#SBATCH --gres=gpu:1"; echo "#SBATCH --cpus-per-task=8"; echo "#SBATCH --mem=64G"
    echo "#SBATCH -t $wall"; echo "#SBATCH -J pg_$name"; echo "#SBATCH --output=$E/logs/$name.log"; echo "#SBATCH --error=$E/logs/$name.log"
    echo "set -e; cd $CODE; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
    echo "[ -f $ctl ] || \$PY scripts/train.py --model $ds --nfe $n --seed $s $flags ${ck:+--checkpoints $ck} --out $ctl"
    echo "\$PY scripts/evaluate.py --model $ds --control $ctl --out $E/scores/${name}_50k.json"
    for c in ${ck//,/ }; do
      echo "\$PY scripts/evaluate.py --model $ds --control $E/controls/${name}_step$c.json --count 10000 --noise val --no-dino --out $E/scores/${name}_step${c}_val10k.json"
    done
    if [ "$arm" = base ] && [ "$n" = 4 ]; then echo "\$PY scripts/first_step_sensitivity.py --model $ds --control $ctl --out $E/scores/${name}_firststep.json"; fi
  } > $E/sbatch/$name.sbatch
  echo "$name $(sbatch --parsable $E/sbatch/$name.sbatch)" | tee -a $E/jobs.txt
}
for s in 123 124 125; do
  # Step 1 (AFS) + same-code baselines
  for ds in cifar10 afhqv2; do for n in 4 6; do
    sub $ds base $n $s 03:00:00 "--steps $K"
    sub $ds afs $n $s 03:00:00 "--steps $K --afs"
  done; done
  sub ffhq base 4 $s 03:00:00 "--steps $K"
  # Step 2 (CIFAR N4): (a) = cifar10 base N4; (b) 10x steps; (c) B=256; (d) B=256 10x steps
  sub cifar10 b32x10 4 $s 10:00:00 "--steps $K10" "$K,11600,29000,$K10"
  sub cifar10 b256 4 $s 06:00:00 "--steps $K --batch 256"
  sub cifar10 b256x10 4 $s 48:00:00 "--steps $K10 --batch 256" "$K,11600,29000,$K10"
  # Step 3 (features)
  for ds in cifar10 afhqv2 ffhq; do sub $ds vgg16 4 $s 03:00:00 "--steps $K --features vgg16"; done
  sub cifar10 sslr18 4 $s 03:00:00 "--steps $K --features ssl_r18"
  # Step 4 (pairing / perceptual)
  sub cifar10 lpips 4 $s 03:00:00 "--steps $K --objective lpips"
  sub cifar10 lpipsmmd 4 $s 03:00:00 "--steps $K --objective lpips_mmd"
done
