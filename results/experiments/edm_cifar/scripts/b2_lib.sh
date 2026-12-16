#!/bin/bash
# sourced by learned-solver jobs; N=number of images (default 50000), RES=results file
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar
V=$E/vendor/b2; S=$E/scripts; CK=$E/ckpt; PKL=$CK/edm-cifar10-32x32-uncond-vp.pkl; REF=$CK/cifar10-32x32.npz
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTHONPATH=$V/pylib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 30000))
N=${N:-50000}; RES=${RES:-$E/results.jsonl}; T=/tmp/${SLURM_JOB_ID:-local}; mkdir -p $T $V/runs
last=$((N-1))
png_fid() { # images dir -> fid file
  echo imgs=$(find $1 -name "*.png" | wc -l); PYTHONPATH=$V/edm:$PYTHONPATH $PY $S/fid_local.py calc --images=$1 --ref=$REF > $2 2>&1; tail -8 $2
}
rec() { $PY $S/b2_record.py --out $RES --n $N "$@"; }
gas_cell() { # arm nfe
  cd $V/GAS; rm -rf $T/o; $PY generate.py --config=configs/edm/cifar10.yaml --outdir=$T/o --seeds=${GS0:-50000}-$((${GS0:-50000}+last)) --batch=500 --steps=$2 --checkpoint_path=$V/ckpt/gas/$1_NFE=$2
  png_fid $T/o/images $T/fid.txt
  rec --method $1 --nfe $2 --seeds ${GS0:-50000}-$((${GS0:-50000}+last)) --schedule learned --afs false --code 3145tttt/GAS --fidfile $T/fid.txt --notes "official HF student edm/cifar10; seeds 50000+ per README (teacher data used 0-49999); released artifact, no calibration cost here"
  rm -rf $T/o
}
amed_cell() { # expdir nfe method
  cd $V/diff-sampler/amed-solver-main; rm -rf $T/o
  $PY sample.py --predictor_path=$V/ckpt/amed/exps/$1/network-snapshot-000010.pkl --batch=500 --seeds=${AS0:-0}-$((${AS0:-0}+last)) --outdir=$T/o --subdirs
  png_fid $T/o $T/fid.txt
  rec --method $3 --nfe $2 --seeds ${AS0:-0}-$((${AS0:-0}+last)) --schedule "$1" --afs true --code zju-pi/diff-sampler/amed-solver-main --fidfile $T/fid.txt --notes "released predictor $1; AFS on per official recipe (NFE counts AFS saving); no calibration cost here"
  rm -rf $T/o
}
dpmv3_cell() { # nfe
  rm -rf $T/o; $PY $S/dpmv3_gen.py --steps $1 --outdir=$T/o --pkl $PKL --n $N
  png_fid $T/o $T/fid.txt
  rec --method DPM-Solver-v3 --nfe $1 --seeds 0-$last --schedule logSNR --afs false --code thu-ml/DPM-Solver-v3 --fidfile $T/fid.txt --notes "released EMS edm-cifar10-32x32-uncond-vp, order 3, p_pseudo=steps<=5, corrector=steps<=6 per official sample.py; own driver with per-seed latents"
  rm -rf $T/o
}
gits_cell() { # nfe
  cd $V/diff-sampler/gits-main; rm -rf $T/o
  $PY sample.py --dataset_name=cifar10 --batch=500 --seeds=0-$last --outdir=$T/o --solver=ipndm --num_steps=$(($1+1)) --afs=False --schedule_type=polynomial --schedule_rho=7 --max_order=4 --dp=True --metric=dev --coeff=1.15 --num_steps_tea=61
  png_fid $T/o $T/fid.txt
  rec --method GITS --nfe $1 --seeds 0-$last --schedule "dp search, ipndm, tea61" --afs false --code zju-pi/diff-sampler/gits-main --fidfile $T/fid.txt --source ours --notes "official DP search at run time (num_warmup 256 default), base solver ipndm max_order 4 per README"
  rm -rf $T/o
}
ld3_cell() { # nfe
  cd $V/LD3; rm -rf $T/d; k=$1; nlog=$V/runs/j${SLURM_JOB_ID:-local}/ld3_nfe$k
  $PY gen_data.py --all_config configs/cifar10.yml --total_samples ${NTRAIN:-100} --sampling_batch_size 10 --steps 20 --solver_name uni_pc --skip_type edm --save_pt --data_dir $T/d --low_gpu
  $PY main.py --all_config configs/cifar10.yml --data_dir $(dirname $(find $T/d -name "*.pt" | head -1)) --num_train ${NT:-50} --num_valid ${NT:-50} --main_train_batch_size 1 --main_valid_batch_size 10 --solver_name uni_pc --training_rounds_v1 ${R1:-2} --training_rounds_v2 ${R2:-5} --steps $k --log_path $nlog
  d=$(ls -d $nlog/*/ | head -1)
  $PY compute_fid.py --all_config configs/cifar10.yml --total_samples $N --sampling_batch_size 150 --steps $k --skip_type edm --solver_name uni_pc --learn --load_from ${d}best_v2.pt > $T/fid.txt 2>&1; tail -5 $T/fid.txt
  rec --method LD3 --nfe $k --seeds "torch.randn seed 0 (own loop)" --schedule learned --afs false --code vinhsuhi/LD3 --source ours --fidfile $T/fid.txt --notes "uni_pc bh1 order3, teacher uni_pc NFE20 edm 100 samples, 50 train/50 valid, rounds 2+5; FID from official compute_fid.py (EDM detector+ref, local); calibration = teacher 100x20 NFE + training"
  rm -rf $T/d
}
bez_cell() { # nfe
  cd $V/BezierFlow; rm -rf $T/d; k=$1; nlog=$V/runs/j${SLURM_JOB_ID:-local}/bez_nfe$k
  $PY gen_data.py --all_config configs/cifar10_edm.yml --total_samples ${NTRAIN:-400} --sampling_batch_size 10 --steps 1000 --solver_name rk45 --skip_type edm --save_pt --data_dir $T/d
  dd=$(dirname $(find $T/d -name '*.pt' | head -1))
  $PY train.py --all_config configs/cifar10_edm.yml --data_dir $dd --solver_name uni_pc --steps $k --log_path $nlog ${TRAIN_EXTRA}
  $PY compute_fid.py --all_config configs/cifar10_edm.yml --total_samples $N --sampling_batch_size 150 --solver_name uni_pc --steps $k --skip_type edm --load_from $nlog/ ${TRAIN_EXTRA} > $T/fid.txt 2>&1; tail -5 $T/fid.txt
  rec --method BezierFlow --nfe $k --seeds "sampling_seed 0 (own loop)" --schedule learned-bezier --afs false --code KAIST-Visual-AI-Group/BezierFlow --source ours --fidfile $T/fid.txt --notes "uni_pc student, teacher RK45-1000 400 samples, 200 train/200 valid; official compute_fid.py; calibration = teacher 400x~1000 NFE + training"
  rm -rf $T/d
}
