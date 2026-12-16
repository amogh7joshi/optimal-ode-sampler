#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --exclude=tiger-g06c1g4
#SBATCH -J cfg_checks
#SBATCH --output=results/experiments/cfg_ablation/logs/checks.log
#SBATCH --error=results/experiments/cfg_ablation/logs/checks.log
# GPU checks of the CFG-ablation tooling. Submit from the repo root: sbatch results/experiments/cfg_ablation/checks.sbatch
# 1. backbones: sit_cfg1.375 == sit (bitwise), new velocity == old formula, per-sample t == scalar t, guidance / data folders
# 2. paired-MSE objective vs the historical final_flow.design MSE (termcost Bmsefree_N4_s123_ema and the Euler init; same
#    calib minibatch; normaliser on val[:128] as final_flow and on all 256 val as src)
# 3. per-sample gradients on SiT (n = 64): mean vs full-batch autograd, own coordinates vs autograd (MSE, MMD)
# 4. analyze_control.py timings: N4 MSE free and N6 MSE fixed (historical termcost, CFG 1.375); cross-guidance smoke if the
#    CFG 2.0 teacher data is complete
# 5. evaluate.py: sit vs sit_cfg1.375 (1k, no DINO, equal up to seconds) and a --guidance 2.0 smoke
# 6. 20-step train smokes: sit_cfg1.375 --objective mse, free and --fixed-endpoint (deleted after)
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/cfg_ablation
C=$E/checks/gpu
T=results/experiments/final_ours/sit/termcost/controls
B=results/experiments/final_ours/sit/controls/B_N4_s123_ema.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $C/smoke
run() { echo "== $*"; "$@"; echo "exit $?"; }
run $PY $E/checks/check_gpu.py backbone
run $PY $E/checks/check_gpu.py hist
run $PY $E/checks/check_gpu.py src
rm -f $C/hist_tensors.pt
run $PY $E/checks/check_gpu.py grads
run $PY scripts/analyze_control.py --model sit_cfg1.375 --control $T/Bmsefree_N4_s123_ema.json --out $C/analyze_Bmsefree_N4_s123.json
run $PY scripts/analyze_control.py --model sit_cfg1.375 --control $T/Bmsefix_N6_s123_ema.json --out $C/analyze_Bmsefix_N6_s123.json
if [ -f data/training/sit_cfg2.0/bank.pt ] && [ -f data/training/sit_cfg2.0/test.pt ]; then
  run $PY scripts/analyze_control.py --model sit --control $B --guidance 2.0 --n 256 --out $C/analyze_B_N4_s123_at2.0.json
fi
run $PY scripts/evaluate.py --model sit --control $B --count 1000 --no-dino --out $C/smoke/eval_sit.json
run $PY scripts/evaluate.py --model sit_cfg1.375 --control $B --count 1000 --no-dino --out $C/smoke/eval_sitcfg1375.json
$PY -c "import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:3]); [d.pop(k) for d in (a,b) for k in ('seconds','model')]; print('evaluate sit vs sit_cfg1.375 equal up to seconds/model:', a==b, a['fid'], b['fid'])" $C/smoke/eval_sit.json $C/smoke/eval_sitcfg1375.json
run $PY scripts/evaluate.py --model sit --control $B --guidance 2.0 --count 1000 --no-dino --out $C/eval_guidance_smoke.json
for ep in "" "--fixed-endpoint"; do
  run $PY scripts/train.py --model sit_cfg1.375 --nfe 4 --seed 123 --steps 20 --space S2_full_history --objective mse $ep --out $C/smoke/mse$ep.json
done
$PY -c "import json,sys; [print(f, (d:=json.load(open(f)))['objective'], d['constants'], d['denoiser_form']['a'][-1], d['steps'], d['val_cost_start'], d['val_cost']) for f in sys.argv[1:]]" $C/smoke/mse*.json
rm -rf $C/smoke
echo "== summary"
$PY - <<'EOF'
import json
C = "results/experiments/cfg_ablation/checks/gpu"
b = json.load(open(f"{C}/backbone.json"))
print("backbone:", {k: v for k, v in b.items() if "bitwise" in k}, b["data"])
m = json.load(open(f"{C}/mse_vs_hist.json"))
print("same minibatch:", m["same_minibatch"], "| norm val128 rel vs hist", m["norm_val128_rel_vs_hist"], "| src norm val256 / val128", m["norm_src_val256"], m["norm_src_val128"])
for k in ("euler_tableau", "ctl_tableau", "ctl_S2_velocity_form"):
    r = m[k]
    print(f"{k}: mse {r['mse']:.6e} rel vs hist {r['mse_rel_vs_hist']:.2e}; loss(norm128) rel vs hist {r['loss_norm128_rel_vs_hist']:.2e}; x maxabs {r['x_max_abs_diff_vs_hist']:.2e}; val256 rel {r['val256_mse_rel_vs_hist']:.2e}")
print("grads:", json.dumps(json.load(open(f"{C}/grads.json"))))
for f in ("analyze_Bmsefree_N4_s123", "analyze_Bmsefix_N6_s123", "analyze_B_N4_s123_at2.0"):
    try:
        a = json.load(open(f"{C}/{f}.json"))
    except FileNotFoundError:
        continue
    t = a.get("terminal", {})
    print(f, "heldout", a["heldout"], "ratio", {k: a["cancellation"][k]["all"]["ratio"] for k in ("mse", "mmd")}, "seconds", a["seconds"], a["total_seconds"],
          "terminal mmd dJ/dsigma own vs endpoint.py", t.get("mmd", {}).get("dJ_dsigma_N"), t.get("endpoint_sensitivity", {}).get("S2", {}).get("dJ_dsigma_N"))
print("guidance smoke:", {k: v for k, v in json.load(open(f"{C}/eval_guidance_smoke.json")).items() if k in ("fid", "guidance", "train_guidance", "train_model")})
EOF
