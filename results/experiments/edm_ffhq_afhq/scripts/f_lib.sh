#!/bin/bash
# sourced by GAS / AMED cell jobs on FFHQ-64 / AFHQv2-64; needs DS (ffhq|afhqv2); N images (default 50000), RES results file
A=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
F=$A/edm_ffhq_afhq; EC=$A/edm_cifar; V=$EC/vendor/b2; S=$EC/scripts
REF=$F/ckpt/$DS-64x64.npz
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTHONPATH=$V/pylib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 30000))
N=${N:-50000}; RES=${RES:-$F/results.jsonl}; T=/tmp/${SLURM_JOB_ID:-local}; mkdir -p $T; last=$((N-1))
png_fid() { PYTHONPATH=$V/edm:$PYTHONPATH $PY $S/fid_local.py calc --images=$1 --ref=$REF --num=$N > $2 2>&1; tail -8 $2; }
gas_cell() { # arm nfe
  cd $V/GAS; rm -rf $T/o; $PY generate.py --config=configs/edm/$DS.yaml --outdir=$T/o --seeds=50000-$((50000+last)) --batch=250 --steps=$2 --checkpoint_path=$F/ckpt/gas_hf/edm/$DS/$1_NFE=$2
  png_fid $T/o/images $T/fid.txt
  $PY $S/b2_record.py --out $RES --n $N --method $1 --nfe $2 --seeds 50000-$((50000+last)) --schedule learned --afs false --code 3145tttt/GAS --fidfile $T/fid.txt --notes "dataset $DS; official HF student edm/$DS; seeds 50000+ per README; released artifact, no calibration cost here"
  rm -rf $T/o
}
amed_cell() { # expdir nfe method
  cd $V/diff-sampler/amed-solver-main; rm -rf $T/o
  $PY sample.py --predictor_path=$V/ckpt/amed/exps/$1/network-snapshot-000010.pkl --batch=250 --seeds=0-$last --outdir=$T/o --subdirs
  png_fid $T/o $T/fid.txt
  $PY $S/b2_record.py --out $RES --n $N --method $3 --nfe $2 --seeds 0-$last --schedule "$1" --afs true --code zju-pi/diff-sampler/amed-solver-main --fidfile $T/fid.txt --notes "dataset $DS; released predictor $1; AFS on per official recipe (NFE counts AFS saving); no calibration cost here"
  rm -rf $T/o
}
