#!/bin/bash
# Phase I consolidation: Task 1 seeds, Task 2 independent population, Task 3 fidelity (N3 SiT fidelity already ran as the smoke). Run from anywhere; prints job ids by task.
set -e
ROOT=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
cd $ROOT
C=.; S=$C/sit_xl2; E=$C/edm_cifar; K=$C/consolidated; L=$K/logs
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
SB="sbatch --parsable -A fheide --gres=gpu:1 --cpus-per-task=8 --exclude=tiger-g06c1g4 --kill-on-invalid-dep=yes"
sub() { # name wall mem dep cmd
  local dep=""; [ -n "$4" ] && dep="--dependency=$4"
  $SB --job-name=$1 --time=$2 --mem=$3 $dep --output=$L/$1.log --error=$L/$1.log \
    --wrap="cd $ROOT && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4 && $5"
}
J1=""; J2=""; J3=""
SG="$PY -u $S/bench/scripts/gen_arm.py --cfg 1.375 --cfg-all-channels --adm"
# Task 1 SiT: two new calibration sets (offsets 10, 20 -> calib seeds 40, 50; val 41, 51), new optimiser seeds, MMD-only from euler, 1800 s
for off in 10 20; do
  k=$((off/10+1)); osd=$((122+k))
  R=$(sub c_sit_refs_off$off 00:16:00 64G "" "$PY -u $S/controlled/scripts/refs_guid.py --part calib --seed-offset $off && $PY -u $S/controlled/scripts/refs_guid.py --part val --seed-offset $off")
  J1="$J1 $R"
  for n in 3 4 5 6; do
    nm=g1375c4_s_mmd_sd${k}_N$n
    D=$(sub c_sit_d_sd${k}_N$n 00:40:00 64G afterok:$R "$PY -u $S/controlled/scripts/design2.py --name $nm --n $n --init euler --objective mmd --budget-s 1800 --calib refs_calib_off$off.pt --val refs_val_off$off.pt --seed $osd")
    J1="$J1 $D"
    for s in 0 1 2 3 4; do J1="$J1 $(sub c_sit_g_sd${k}_N${n}_$s 00:25:00 64G afterok:$D "$SG --arm ctl_$nm --shard $s")"; done
  done
done
# Task 2 SiT: independent 50k population (noise seed 21)
for arm in ctl_g1375c4_s_mmd_N3 ctl_g1375c4_s_mmd_N4 ctl_g1375c4_s_mmd_N5 ctl_g1375c4_s_mmd_N6 dss5 dss6 unipc3_N3 unipc3_N4 unipc3_N5 unipc3_N6 ab3_N3 ab3_N4 ab3_N5 ab3_N6; do
  for s in 0 1 2 3 4; do J2="$J2 $(sub c_sit_pop_${arm#ctl_g1375c4_}_$s 00:25:00 64G "" "$SG --arm $arm --shard $s --pop-seed 21")"; done
done
# Task 1 EDM: new calibration seed ranges (offsets 100000, 200000), new optimiser seeds, MMD-only from ddim, 1500 s, then 50k FID
ER="$PY -u $E/scripts/run_arms.py"
for k in 2 3; do
  off=$((k-1))00000; osd=$((122+k))
  R=$(sub c_edm_refs_r$k 00:15:00 32G "" "mkdir -p $E/refs_off$off && $PY -u $E/scripts/make_refs_edm.py --splits calib,val --seed-offset $off --out-dir $E/refs_off$off && ln -sf ../refs/bank.pt $E/refs_off$off/bank.pt && ln -sf ../refs/test.pt $E/refs_off$off/test.pt")
  J1="$J1 $R"; DS=""; ARMS=""
  for n in 3 4 5 6; do
    D=$(sub c_edm_d_r${k}_N$n 00:35:00 32G afterok:$R "$PY -u $E/scripts/design_edm.py --name s_mmd_r${k}_N$n --n $n --init ddim --objective mmd --budget-s 1500 --refs-dir $E/refs_off$off --seed $osd")
    DS="$DS:$D"; ARMS="$ARMS,ctl_s_mmd_r${k}_N$n:$n"; J1="$J1 $D"
  done
  J1="$J1 $(sub c_edm_eval_r$k 00:15:00 32G afterok${DS} "$ER --arms ${ARMS#,}")"
done
# Task 2 EDM: seeds 100000-149999
PR=$E/results_pop2.jsonl
J2="$J2 $(sub c_edm_pop_ours 00:15:00 32G "" "$ER --seed-start 100000 --results $PR --arms ctl_s_mmd_N3:3,ctl_s_mmd_N4:4,ctl_s_mmd_N5:5,ctl_s_mmd_N6:6")"
J2="$J2 $(sub c_edm_pop_ipndmafs 00:15:00 32G "" "$ER --seed-start 100000 --results $PR --arms ipndm:3:afs,ipndm:4:afs,ipndm:5:afs,ipndm:6:afs")"
BJ="RES=$PR GS0=100000 AS0=100000 BEZ_NOISE_SEED=100000 bash $E/scripts/b2_job.sh"
J2="$J2 $(sub c_edm_pop_gas 00:20:00 32G "" "$BJ 'gas_cell GAS 4' 'gas_cell GAS 6'")"
J2="$J2 $(sub c_edm_pop_gs 00:20:00 32G "" "$BJ 'gas_cell GS 4' 'gas_cell GS 6'")"
J2="$J2 $(sub c_edm_pop_amed 00:18:00 32G "" "$BJ 'amed_cell 00004-cifar10-3-3-ipndm-ipndm-2-poly7.0-afs 3 AMED-Plugin-iPNDM' 'amed_cell 00005-cifar10-4-5-ipndm-ipndm-2-poly7.0-afs 5 AMED-Plugin-iPNDM'")"
J2="$J2 $(sub c_edm_pop_bez 00:25:00 32G "" "RES=$PR BEZ_NOISE_SEED=100000 bash $E/scripts/b2_pop.sh 'bez_pop_cell 4 j5328496' 'bez_pop_cell 5 j5328497' 'bez_pop_cell 6 j5328498'")"
# Task 3: fidelity (SiT N3 done in the smoke)
F=""
declare -A FW=([4]=00:10:00 [5]=00:11:00 [6]=00:13:00 [8]=00:16:00 [10]=00:20:00)
for n in 4 5 6 8 10; do F="$F:$(sub c_fid_sit_N$n ${FW[$n]} 64G "" "$PY -u $K/scripts/fidelity_sit.py --n $n")"; done
F="$F:$(sub c_fid_edm 00:25:00 32G "" "$PY -u $K/scripts/fidelity_edm.py")"
J3=$(sub c_fid_merge 00:05:00 8G afterok$F "$PY $K/scripts/merge_fidelity.py")
echo "TASK1 $J1"; echo "TASK2 $J2"; echo "TASK3 ${F//:/ } $J3"
