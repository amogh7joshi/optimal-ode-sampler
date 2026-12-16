#!/bin/bash
# usage: bash sit_xl2/grid/scripts/submit_ld3_amed.sh [methods] [models] ; from the repo root
# Section P: LD3 then AMED on SiT-XL/2 g1375c4 and FlowDCN-XL, N3-6, seeds 123/124/125: gate (<=10 min) -> train (afterok gate) -> 50k ADM gen shards (afterok train) -> score (afterany gens).
# Every job carries --deadline (freeze: wall must end by 15:30Z Dec 10 = 10:30 local), so SLURM drops what cannot finish in time.
R=.
SC=$R/sit_xl2/grid/scripts
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
DL=2026-12-10T10:30:00
METHODS=${1:-"ld3 amed"}
MODELS=${2:-"sit fdcn"}
ENVS="cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export SIT_GUIDANCE=g1375c4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
declare -A ROOT=([sit]=$R/sit_xl2 [fdcn]=$R/flowdcn)
declare -A PAIR=([3]=00:26:00 [4]=00:28:00 [5]=00:30:00 [6]=00:32:00)
declare -A ONE=([3]=00:14:00 [4]=00:15:00 [5]=00:16:00 [6]=00:17:00)
sub() {
  # sub <dir> <name> <wall> <dep> <gpu|cpu> <cmd...>
  dir=$1; name=$2; tl=$3; dep=$4; kind=$5; shift 5
  depflag=""; [ -n "$dep" ] && depflag="--dependency=$dep"
  res="--gres=gpu:1 --mem=64G --cpus-per-task=8 --exclude=tiger-g06c1g4"; [ $kind = cpu ] && res="--mem=64G --cpus-per-task=16"
  j=$(sbatch --parsable $depflag --deadline=$DL --job-name=$name --output=$dir/logs/$name.log --error=$dir/logs/$name.log --time=$tl -A fheide $res \
    --ntasks-per-node=1 --nodes=1 --wrap="$ENVS && $*") || { echo "REFUSED $name" >&2; return 1; }
  echo "$j $name $tl ${dep:-none}" >> $dir/jobs.txt
  echo $j
}
for m in $METHODS; do
  for md in $MODELS; do
    D=${ROOT[$md]}/grid/$m
    mkdir -p $D/logs
    [ -f $D/README.md ] || cat > $D/README.md <<EOF
# $m on $md (section P learned-baseline grid)
Port: $SC/flow_learned.py (official code via edm2_img512/scripts/learned_edm2.py; flow model wrapped as an EDM/VE denoiser, sigma=(1-t)/t, official EDM range 80->0.002).
Recipe: official defaults as in the EDM2 port budget A; no per-model tuning. Teacher = our reference solver (dopri5 tol 1e-5, CFG 1.375 all 4 ch).
LD3: 50 train / 50 valid from controlled refs (seed s -> disjoint slice 50*(s-123)), uni_pc bh2 order 3, batch 2/25, L2 on latents, train(2,3); scored = LAST iterate (best-on-valid also saved in N<n>_s<seed>/t_steps_grid.pt).
AMED: AMED-Plugin (r + scale_dir 0.01), AFS for odd NFE, bs 64 (micro 16), Adam 5e-3, polynomial rho 7, teacher dopri5 online at the student grid, cap 2700 s / 20 kimg; scored = last iterate (official has no EMA).
Seeds 123/124/125 (cell < 1 GPU-h). Gate: untrained port == the classical solver it starts from (LD3: uniform-logSNR UniPC-3 vs the model's diffusers UniPC-3 in flow coords on the same grid; AMED: r=0.5 stub vs inline geometric midpoint), rel L2 < 1e-4, tf32 off.
Smoke on tiger3-vis (L4) before submission: SiT gate LD3 rel L2 0.9e-6..1.3e-6 (N3-6), AMED 2.7e-6 / 2.5e-6 (nfe4/6).
Eval: $SC/gen_grid.py (same 50k balanced set, noise seed 20, as gen_arm) -> <model>/bench/feats_adm/grid_${m}_N<n>_s<seed>_cfg1.375ch4_shard*.npz; scored by the model's own path (SiT score_adm.py -> scores_adm_all.json; FlowDCN score_fdcn.py -> scores_adm.json).
Rows: keys grid_${m}_N<n>_s<seed>_cfg1.375ch4. Job ids: jobs.txt.
EOF
    g=$(sub $D gate_${m}_$md 00:10:00 "" gpu $PY -I -u $SC/flow_learned.py gate --model $md --method $m) || exit 1
    for n in 3 4 5 6; do
      gens=""
      for s in 123 124 125; do
        if [ $m = ld3 ]; then
          t=$(sub $D tr_${m}_${md}_N${n}_s$s 00:40:00 afterok:$g gpu $PY -I -u $SC/flow_learned.py ld3 --model $md --n $n --seed $s) || exit 1
        else
          t=$(sub $D tr_${m}_${md}_N${n}_s$s 00:55:00 afterok:$g gpu $PY -I -u $SC/flow_learned.py amed --model $md --n $n --seed $s --cap-s 2700 --kimg 20) || exit 1
        fi
        G="$PY -I -u $SC/gen_grid.py --model $md --method $m --n $n --seed $s --shards"
        if [ $md = sit ]; then
          a=$(sub $D g_${m}_${md}_N${n}_s${s}_012 00:38:00 afterok:$t gpu $G 0 1 2) || exit 1
          b=$(sub $D g_${m}_${md}_N${n}_s${s}_34 00:28:00 afterok:$t gpu $G 3 4) || exit 1
          gens="$gens:$a:$b"
        else
          a=$(sub $D g_${m}_${md}_N${n}_s${s}_01 ${PAIR[$n]} afterok:$t gpu $G 0 1) || exit 1
          b=$(sub $D g_${m}_${md}_N${n}_s${s}_23 ${PAIR[$n]} afterok:$t gpu $G 2 3) || exit 1
          c=$(sub $D g_${m}_${md}_N${n}_s${s}_4 ${ONE[$n]} afterok:$t gpu $G 4) || exit 1
          gens="$gens:$a:$b:$c"
        fi
      done
      if [ $md = sit ]; then
        sub $D sc_${m}_${md}_N$n 01:30:00 afterany$gens cpu $PY -I -u $SC/score_sit_grid.py grid_${m}_N${n}_ > /dev/null || exit 1
      else
        sub $D sc_${m}_${md}_N$n 01:30:00 afterany$gens cpu flock $R/flowdcn/grid/score_fdcn.lock $PY -I -u $R/flowdcn/scripts/score_fdcn.py > /dev/null || exit 1
      fi
    done
    echo "$m $md: $(wc -l < $D/jobs.txt) jobs"
  done
done
