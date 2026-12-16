#!/bin/bash
# Packed submission (Amogh 12-15: right-size jobs). One GPU job per (dataset, arm, N) runs its seeds concurrently on one H100
# (measured peak GPU memory, B=32: cifar10 4.2 GiB, lpips 6.2, afhqv2 10.0; B=256 cifar10 > 21 GiB -> B=256 arms stay 1 per GPU).
# Host RSS per process ~2.2 GB (smoke MaxRSS) -> --mem 16G packed / 8G single. Per seed: train -> FID-50k + FD-DINOv2 ->
# checkpoint FID-10k (val noise) -> first-step sensitivity (base N4). Walls: measured H100 speed x ~1.6 for 3-way sharing, + evals.
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap
CODE=/scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
K=5800; K10=58000
sub() {  # ds arm nfe "seeds" wall mem "train flags" [checkpoints]
  local ds=$1 arm=$2 n=$3 seeds=$4 wall=$5 mem=$6 flags=$7 ck=$8 name=${1}_${2}_N${3}_s${4// /-}
  {
    echo "#!/bin/bash"
    echo "#SBATCH -A fheide"; echo "#SBATCH --nice=0"; echo "#SBATCH --gres=gpu:1"; echo "#SBATCH --cpus-per-task=6"; echo "#SBATCH --mem=$mem"
    echo "#SBATCH -t $wall"; echo "#SBATCH -J pg_$name"; echo "#SBATCH --output=$E/logs/$name.log"; echo "#SBATCH --error=$E/logs/$name.log"
    echo "set -o pipefail; cd $CODE; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python; pids=()"
    for s in $seeds; do
      local one=${ds}_${arm}_N${n}_s$s ctl=$E/controls/${ds}_${arm}_N${n}_s$s.json
      echo "( set -e"
      echo "  [ -f $ctl ] || \$PY scripts/train.py --model $ds --nfe $n --seed $s $flags ${ck:+--checkpoints $ck} --out $ctl"
      echo "  \$PY scripts/evaluate.py --model $ds --control $ctl --out $E/scores/${one}_50k.json"
      for c in ${ck//,/ }; do
        echo "  \$PY scripts/evaluate.py --model $ds --control $E/controls/${one}_step$c.json --count 10000 --noise val --no-dino --out $E/scores/${one}_step${c}_val10k.json"
      done
      [ "$arm" = base ] && [ "$n" = 4 ] && echo "  \$PY scripts/first_step_sensitivity.py --model $ds --control $ctl --out $E/scores/${one}_firststep.json"
      echo ") 2>&1 | grep --line-buffered -v 'xFormers\|warnings.warn' | sed -u 's/^/[s$s] /' & pids+=(\$!)"
    done
    echo 'rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc'
  } > $E/sbatch/$name.sbatch
  echo "$name $(sbatch --parsable $E/sbatch/$name.sbatch)" | tee -a $E/jobs.txt
}
S3="123 124 125"
sub cifar10 base 4 "124 125" 01:30:00 16G "--steps $K"
sub cifar10 afs 4 "$S3" 01:30:00 16G "--steps $K --afs"
sub cifar10 base 6 "$S3" 02:00:00 16G "--steps $K"
sub cifar10 afs 6 "$S3" 02:00:00 16G "--steps $K --afs"
sub afhqv2 base 4 "$S3" 03:00:00 16G "--steps $K"
sub afhqv2 afs 4 "$S3" 03:00:00 16G "--steps $K --afs"
sub afhqv2 base 6 "$S3" 04:00:00 16G "--steps $K"
sub afhqv2 afs 6 "$S3" 04:00:00 16G "--steps $K --afs"
sub ffhq base 4 "$S3" 03:00:00 16G "--steps $K"
sub cifar10 b32x10 4 "$S3" 09:00:00 16G "--steps $K10" "$K,11600,29000,$K10"
for s in $S3; do sub cifar10 b256 4 "$s" 03:30:00 8G "--steps $K --batch 256"; done
for s in $S3; do sub cifar10 b256x10 4 "$s" 30:00:00 8G "--steps $K10 --batch 256" "$K,11600,29000,$K10"; done
sub cifar10 vgg16 4 "$S3" 01:30:00 16G "--steps $K --features vgg16"
sub afhqv2 vgg16 4 "$S3" 03:00:00 16G "--steps $K --features vgg16"
sub ffhq vgg16 4 "$S3" 03:00:00 16G "--steps $K --features vgg16"
sub cifar10 sslr18 4 "$S3" 01:30:00 16G "--steps $K --features ssl_r18"
sub cifar10 lpips 4 "$S3" 01:45:00 16G "--steps $K --objective lpips"
sub cifar10 lpipsmmd 4 "$S3" 01:45:00 16G "--steps $K --objective lpips_mmd"
