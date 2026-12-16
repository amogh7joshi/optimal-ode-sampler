#!/bin/bash
# usage: b2_pop.sh "<cell cmd>" ...; BezierFlow evaluation of an already trained student (seed-0 run dir) on a fresh noise stream BEZ_NOISE_SEED
source /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/scripts/b2_lib.sh
bez_pop_cell() { # nfe jobdir
  cd $V/BezierFlow; k=$1; nlog=$V/runs/$2/bez_nfe$k
  BEZ_NOISE_SEED=$BEZ_NOISE_SEED $PY compute_fid.py --all_config configs/cifar10_edm.yml --total_samples $N --sampling_batch_size 150 --solver_name uni_pc --steps $k --skip_type edm --load_from $nlog/ > $T/fid.txt 2>&1; tail -5 $T/fid.txt
  rec --method BezierFlow --nfe $k --seeds "own loop torch seed $BEZ_NOISE_SEED" --schedule learned-bezier --afs false --code KAIST-Visual-AI-Group/BezierFlow --source ours --fidfile $T/fid.txt --notes "independent-population re-evaluation of the trained seed-0 student ($2), same protocol, fresh noise stream"
}
for c in "$@"; do echo "=== $c"; date +%T; eval "$c"; done
