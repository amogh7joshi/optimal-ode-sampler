#!/bin/bash
# SD1.5 COCO-30k: per arm K generation shards (40 min walls, K from smoke throughput sec/img = A + B*N) + one CPU scoring job (afterok)
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=sd15_coco
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
A=${A:?set A (sec/img fixed)}
B=${B:?set B (sec/img per NFE)}
WORK_S=${WORK_S:-1980}
sb() { # name wall_min dep extra cmd
  local log=$X/logs/$1.log
  local d=""; [ -n "$3" ] && d="--dependency=afterok:$3"
  sbatch --parsable -A fheide $4 -t $2 -J $1 $d --output=$log --error=$log --wrap="$5"
}
arm() { # method nfe
  local name=${1}_N$2
  local k=$(python3 -c "import math; print(max(1, math.ceil(30000 * ($A + $B * $2) / $WORK_S)))")
  local ids=""
  for i in $(seq 0 $((k - 1))); do
    id=$(sb ${name}_s$i 00:40:00 "$SMOKE" "--gres=gpu:1 --mem=48G --cpus-per-task=8" "$PY -I $X/scripts/gen_eval.py --method $1 --nfe $2 --shard $i --nshards $k")
    ids="$ids:$id"
  done
  sc=$(sb ${name}_score 01:05:00 "${ids#:}" "--mem=32G --cpus-per-task=4" "$PY -I $X/scripts/score.py --arm $name")
  echo "$name shards=$k gen=${ids#:} score=$sc" | tee -a $X/jobs.txt
}
echo "# submitted $(date '+%F %T') A=$A B=$B WORK_S=$WORK_S (256-seed chunks are resumable: resubmit a timed-out shard with the same --shard/--nshards)" >> $X/jobs.txt
# smoke gate (<= 10 min, chunk files removed by --cleanup): each code path on 16 images; all arms depend on it (afterok), so a bug leaves them pending
SM="$PY -I $X/scripts/gen_eval.py --num 16 --out $X/smoke_runs --cleanup"
SMOKE=${SMOKE:-}; [ -z "$SMOKE" ] && SMOKE=$(sb sd15_smoke 00:10:00 "" "--gres=gpu:1 --mem=48G --cpus-per-task=8" "nvidia-smi --query-gpu=name --format=csv,noheader && timeout 140 $SM --method ays_dpmpp2m --nfe 10 && timeout 140 $SM --method ipndm_gits --nfe 5 && timeout 140 $SM --method gas --nfe 4 && timeout 140 $SM --method unipc --nfe 4 && rmdir $X/smoke_runs")
echo "smoke $SMOKE" | tee -a $X/jobs.txt
# gate: iPNDM-GITS teacher (Table 18) at NFE 5-8
for n in 5 6 7 8; do arm ipndm_gits $n; done
# released students NFE 4-7
for m in gs gas; do for n in 4 5 6 7; do arm $m $n; done; done
# classical
for m in ddim dpmpp2m unipc; do for n in 4 5 6 7 8 10; do arm $m $n; done; done
# AYS: official SD1.5 10-step schedule only
arm ays_dpmpp2m 10
