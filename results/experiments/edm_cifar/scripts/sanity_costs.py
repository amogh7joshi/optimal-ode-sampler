"""B5 sanity: (equal) staged oc_edm rollout with xi=None / xi=0 / trace equals the live ours3 rollout bitwise; dpm3m init test MSE; (fid) FID-2k of staged controls in a dir."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edm_common as ec  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p = argparse.ArgumentParser()
p.add_argument("--part", required=True)
p.add_argument("--ctl-dir", default="")
a = p.parse_args()
live = load_module("oc_live", HERE / "oc_edm.py")
stage = load_module("oc_stage", HERE / "oc_edm.py")
net = ec.load_net()
with torch.no_grad():
    if a.part == "equal":
        noise = live.seed_noise(list(range(3000000, 3000128)))
        for name in ("ddim_mse_N4", "dpm2m_mse_N6", "ddimlsnr_mmd_N4"):
            prm, sig, C = live.load_control(name)
            x0 = live.rollout(net, noise, sig, C)
            x1 = stage.rollout(net, noise, sig, C)
            x2 = stage.rollout(net, noise, sig, C, xi=torch.zeros(prm["n"], device="cuda"))
            x3 = stage.rollout(net, noise, sig, C, trace=True)[0]
            print(f"EQUAL {name}: max|live - stage xi=None|={float((x0 - x1).abs().max())} xi=0: {float((x0 - x2).abs().max())} trace: {float((x0 - x3).abs().max())}", flush=True)
        test = torch.load(ec.E / "refs" / "test.pt")
        tn, tr = test["noise"].cuda(), test["ref"].cuda()
        for n in (4, 6):
            for init in ("ddimlsnr", "dpm2m", "dpm3m"):
                w0, C0 = stage.init_params(init, n)
                sig = stage.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device="cuda"))
                Ct = torch.tensor(C0, dtype=torch.float32, device="cuda")
                z = torch.cat([stage.rollout(net, tn[i:i + 250], sig, Ct) for i in range(0, len(tn), 250)])
                print(f"INIT N{n} {init}: test_mse={float((z - tr).pow(2).mean()):.5f} C_offdiag={[[round(v, 4) for v in row] for row in C0.tolist()]}", flush=True)
    else:
        for f in sorted(Path(a.ctl_dir).glob("*.json")):
            prm = json.load(open(f))
            sig = torch.tensor(prm["sigmas"], device="cuda")
            C = torch.tensor(prm["C"], device="cuda")
            xi = torch.tensor(prm["xi"], device="cuda") if prm.get("xi") is not None else None
            imgs = ec.gen(lambda n_, lat: stage.rollout(n_, lat, sig, C, xi=xi), net, list(range(2000)), 1000)
            print(f"FID2k {prm['name']}: {ec.fid(imgs):.3f} xi={prm.get('xi')} run_cost={prm.get('run_cost')} lam_run={prm.get('lam_run')} costate_w={prm.get('run_log', [[None, None, None]])[-1][2] if prm.get('run_log') else None} iters={prm['iters']} extra_nfe/it={prm.get('cost_extra_nfe_per_iter')}", flush=True)
