#!/bin/bash
# Single-seed jobs (12-15 ~13:00). Measured on H100: one CIFAR B=32 process saturates the GPU (0.26 s/step alone, 0.51 with 2
# packed, 0.77 with 3) -> packing gives no throughput, only longer walls; so 1 seed per job. Host MaxRSS 3.0 GB -> --mem 8G.
# Walls = measured or estimated run time x ~1.5: CIFAR N4 job (train 5800 + FID-50k + sensitivity) took 29 min (5418030).
# AFHQ/FFHQ estimated 2.2x CIFAR (L4 ratio). b256x10 is set high (decrease-only) and is lowered once b256 measures its rate.
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap
CODE=/scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
K=5800; K10=58000
sub() {  # ds arm nfe seed wall "train flags" [checkpoints]
  local ds=$1 arm=$2 n=$3 s=$4 wall=$5 flags=$6 ck=$7 name=${1}_${2}_N${3}_s${4}
  local ctl=$E/controls/$name.json
  {
    echo "#!/bin/bash"
    echo "#SBATCH -A fheide"; echo "#SBATCH --nice=0"; echo "#SBATCH --gres=gpu:1"; echo "#SBATCH --cpus-per-task=4"; echo "#SBATCH --mem=8G"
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
  for n in 4 6; do
    w=$([ $n = 4 ] && echo 01:40:00 || echo 02:15:00)
    sub afhqv2 base $n $s $w "--steps $K"; sub afhqv2 afs $n $s $w "--steps $K --afs"
  done
  sub cifar10 base 6 $s 01:00:00 "--steps $K"; sub cifar10 afs 6 $s 01:00:00 "--steps $K --afs"
  sub ffhq base 4 $s 01:40:00 "--steps $K"
  sub cifar10 b32x10 4 $s 06:30:00 "--steps $K10" "$K,11600,29000,$K10"
  sub cifar10 b256 4 $s 03:15:00 "--steps $K --batch 256"
  sub cifar10 b256x10 4 $s 34:00:00 "--steps $K10 --batch 256" "$K,11600,29000,$K10"
  sub cifar10 vgg16 4 $s 00:45:00 "--steps $K --features vgg16"
  sub afhqv2 vgg16 4 $s 01:40:00 "--steps $K --features vgg16"
  sub ffhq vgg16 4 $s 01:40:00 "--steps $K --features vgg16"
  sub cifar10 sslr18 4 $s 00:45:00 "--steps $K --features ssl_r18"
  sub cifar10 lpips 4 $s 00:55:00 "--steps $K --objective lpips"
  sub cifar10 lpipsmmd 4 $s 00:55:00 "--steps $K --objective lpips_mmd"
done
