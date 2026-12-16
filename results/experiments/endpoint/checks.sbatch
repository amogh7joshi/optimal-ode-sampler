#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH --exclude=tiger-g06c1g4
#SBATCH -J endpoint_checks
#SBATCH --output=results/experiments/endpoint/logs/checks.log
#SBATCH --error=results/experiments/endpoint/logs/checks.log
# GPU checks of the endpoint tooling (README.md). Submit from the repo root: sbatch results/experiments/endpoint/checks.sbatch
# 1. 2(c) reproduce final_ours/edm2/sigmaN/shadow_price.json (n = 1000) and FD vs autograd on EDM2 (n = 256)
# 2. evaluate.py --noise val reproduces final_ours FID-10k of finB_N4_s123_ema (10.196 / FD-DINOv2 213.9)
# 3. 20-step smoke of A1 / A2 training on sit and edm2 (+ sensitivity of the A2 smokes); smoke controls deleted after
# 4. reference_endpoint.py reproduces final_ours/edm2/sigmaN/trunc/results.json (raw fid10k 5.365 / 5.375 / 5.653 / 10.658)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/endpoint
C=$E/checks
S=results/experiments/final_ours/edm2/sigmaN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $C/smoke
echo "== 1. shadow price reproduction"
$PY scripts/endpoint_sensitivity.py --model edm2 --control $S/controls/sigN_a0p002_s125_ema.json --n 1000 --out $C/shadow_repro_edm2_n1000.json
$PY scripts/endpoint_sensitivity.py --model edm2 --control $S/controls/sigN_a0p002_s125_ema.json --n 256 --fd 0.1,0.03,0.01 --out $C/fd_edm2_n256.json
$PY - <<'EOF'
import json
p, r = json.load(open("results/experiments/final_ours/edm2/sigmaN/shadow_price.json")), json.load(open("results/experiments/endpoint/checks/shadow_repro_edm2_n1000.json"))
for k, v in (("row_unchanged", "dJ_daN_B_row_unchanged"), ("S2", "dJ_daN_c1_reduced"), ("row_scaled", "dJ_daN_B_row_scaled")):
    print(f"{k}: new {r[k]['dJ_dsigma_N']:.6e} paper {p[v]:.6e} rel {abs(r[k]['dJ_dsigma_N'] / p[v] - 1):.2e}; eq28 rel {r[k]['eq28_rel_diff']:.2e}")
print(f"J: new {r['J']:.6e} paper {p['J_heldout_strict_fp32net']:.6e}")
f = json.load(open("results/experiments/endpoint/checks/fd_edm2_n256.json"))
print("FD n256:", f["S2"]["dJ_dsigma_N"], [(d["h_log_sigma"], d["fd_dJ_dsigma_N"], round(d["rel_err"], 5)) for d in f["fd_S2"]])
EOF
echo "== 2. evaluate.py --noise val"
$PY scripts/evaluate.py --model edm2 --control results/experiments/final_ours/edm2/controls/finB_N4_s123_ema.json --noise val --count 10000 --out $C/val10k_finB_N4_s123_ema.json
echo "expected fid 10.195899 fd_dinov2 213.909485 (final_ours/edm2/results.jsonl ours_finB_N4_s123_ema_val10k)"
echo "== 3. smoke"
for m in sit edm2; do
  $PY scripts/train.py --model $m --nfe 4 --seed 123 --steps 20 --space S2_full_history --out $C/smoke/${m}_A1.json
  $PY scripts/train.py --model $m --nfe 4 --seed 123 --steps 20 --space S2_full_history --fixed-endpoint --out $C/smoke/${m}_A2.json
  $PY scripts/endpoint_sensitivity.py --model $m --control $C/smoke/${m}_A2.json --n 256 --fd 0.1 --out $C/smoke/${m}_A2_sens.json
  $PY -c "import json,sys; [print(f, (d:=json.load(open(f)))['constants'], d['denoiser_form']['a'][-1], d['steps'], d['val_cost_start'], d['val_cost']) for f in sys.argv[1:]]" $C/smoke/${m}_A1.json $C/smoke/${m}_A2.json
done
rm -rf $C/smoke
echo "== 4. Heun-64 truncation reproduction"
$PY scripts/reference_endpoint.py --model edm2 --sigmas 0.002,0.01,0.034,0.1 --count 10000 --out $C/trunc_repro_edm2
$PY - <<'EOF'
import json
p, r = json.load(open("results/experiments/final_ours/edm2/sigmaN/trunc/results.json"))["rows"], json.load(open("results/experiments/endpoint/checks/trunc_repro_edm2/results.json"))["rows"]
for k in r:
    print(f"{k}: fid10k new {r[k]['fid']:.3f} paper {p[k]['fid10k']:.3f} | fd_dinov2 new {r[k]['fd_dinov2']:.2f} paper {p[k]['fd_dinov2_10k']:.2f} | nfe {r[k]['nfe_x']}")
EOF
