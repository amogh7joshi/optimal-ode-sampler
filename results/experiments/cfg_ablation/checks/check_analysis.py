"""CPU checks of src/analysis.py on the 2-D toys (flow and diffusion). Run from the repo root:
python results/experiments/cfg_ablation/checks/check_analysis.py --out results/experiments/cfg_ablation/checks/toy/analysis_checks.json

Controls: the endpoint study's toy_moons S2 controls (A1 free, A2 fixed endpoint, N4, 300 steps) and an S3 control trained
here (100 steps). Per (model, control): rollout_copies vs velocity_form.generate (bitwise, fp32); mean of the per-sample
gradients vs the full-batch autograd gradient (MSE and MMD, coefficient space and own coordinates); central finite differences
of J along every excluded coordinate (fp32 nets and fp64 nets); terminal dJ/dsigma_N vs src/endpoint.py; FD normaliser at two
steps. Also: analysis.spread vs analytic/feedback results.json on its stored per-sample gradients.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import endpoint  # noqa: E402
import shooting  # noqa: E402
import velocity_form as vform  # noqa: E402

TOY = ROOT / "results/experiments/endpoint/checks/toy"
N, NFD = 2000, 1000


def rel(a, b):
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def full_batch(bb, vf, noise, ref, cost, bank, obj):
    """Gradient of J wrt shared (alpha, W, t) through velocity_form.generate on the whole set."""
    leaves = [v.detach().clone().requires_grad_() for v in (vf.alpha, vf.W, vf.t)]
    x = vform.generate(bb, vform.VelocityForm(*leaves), noise, None, grad=False)
    J = (x.double() - ref.double()).square().mean() if obj == "mse" else cost.mmd(cost.features(bb, x).double(), bank)
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(J, leaves)])


def own_direct(bb, point, noise, ref, cost, bank, obj):
    """Gradient of J wrt the point's free coordinates by autograd through point.generate."""
    x = point.generate(bb, noise, None)
    J = (x.double() - ref.double()).square().mean() if obj == "mse" else cost.mmd(cost.features(bb, x).double(), bank)
    params, masks = list(point.params.values()), list(analysis.free_entries(point).values())
    gs = torch.autograd.grad(J, params)
    return torch.cat([g.reshape(-1)[m.reshape(-1)] for g, m in zip(gs, masks)])


def J_of(bb, vf, noise, ref, cost, bank):
    x = analysis.samples(bb, vf, noise, None)
    return dict(mse=analysis.mse_value(x, ref), mmd=analysis.mmd_value(cost, bb, x, bank))


def check(bb, saved, fp64: bool) -> dict:
    endpoint.strict(bb)
    dt = torch.float64 if fp64 else torch.float32
    if fp64:
        bb.net.double()
    d = bb.split("test")
    noise, ref = d["noise"][:N].to(dt), d["ref"][:N].to(dt)
    cost, bank = bb.cost(), torch.load(bb.data / "bank.pt").double()
    point = analysis.as_point(saved, "cpu")
    vf = analysis.detached(point.velocity())
    out = dict(space=point.name, precision="fp64 net and states" if fp64 else "fp32 net and states")
    if not fp64:
        A, W, T = analysis.copies(vf, N)
        with torch.no_grad():
            xc = analysis.rollout_copies(bb, A, W, T, noise, None)
        xs = analysis.samples(bb, vf, noise, None, batch=N)
        out["rollout_copies_max_abs_diff_vs_generate"] = float((xc - xs).abs().max())
    x = analysis.samples(bb, vf, noise, None)
    _, lam = analysis.mmd_value(cost, bb, x, bank, grad=True)
    G = dict(mse=analysis.per_sample(bb, vf, noise, None, ref, "mse", 500), mmd=analysis.per_sample(bb, vf, noise, None, ref, "mmd", 500, cost, lam))
    Jac = analysis.jacobian(point)
    for obj, g in G.items():
        out[f"{obj}_mean_per_sample_vs_full_batch_rel"] = rel(g.mean(0), full_batch(bb, vf, noise, ref, cost, bank, obj))
        out[f"{obj}_own_coords_vs_autograd_rel"] = rel(g.mean(0) @ Jac, own_direct(bb, point, noise, ref, cost, bank, obj))
        out[f"{obj}_ratio"] = analysis.spread((g @ Jac).numpy())["ratio"]
    ex = analysis.excluded(point, bb)
    if ex is not None:
        nxt = control_spaces.embed_into(point, ex[0], bb)
        Jn, cn = analysis.jacobian(nxt), analysis.coordinates(nxt)
        col = {(p, i): k for k, (p, i, _) in enumerate(cn)}
        rows = []
        for p, i, lab in ex[1]:
            r = dict(direction=lab)
            for obj, g in G.items():
                r[f"{obj}_autograd"] = float(g.mean(0) @ Jn[:, col[(p, i)]])
            for h in (1e-2, 1e-3) if fp64 else (1e-2, 3e-3):
                jp, jm = J_of(bb, analysis.moved(nxt, p, i, h), noise, ref, cost, bank), J_of(bb, analysis.moved(nxt, p, i, -h), noise, ref, cost, bank)
                for obj in G:
                    fd = (jp[obj] - jm[obj]) / (2 * h)
                    r[f"{obj}_fd_h{h:g}"] = fd
                    r[f"{obj}_fd_rel_err_h{h:g}"] = abs(fd - r[f"{obj}_autograd"]) / max(abs(r[f"{obj}_autograd"]), 1e-300)
            r["rms_h1e-3"] = analysis.rms_change(bb, nxt, p, i, noise[:NFD], None, 1e-3)
            r["rms_h1e-4"] = analysis.rms_change(bb, nxt, p, i, noise[:NFD], None, 1e-4)
            rows.append(r)
        out["excluded"] = dict(relaxation=f"{point.name} -> {ex[0]}", rows=rows)
    if point.name == analysis.S2 and not fp64:
        a = analysis.analyze(bb, saved, n=N, n_fd=NFD, chunk=500, endpoint_n=N)
        t = a["terminal"]
        out["terminal_mmd_dJ_dsigma_N"] = t["mmd"]["dJ_dsigma_N"]
        if "endpoint_sensitivity" in t:
            e = t["endpoint_sensitivity"]["S2"]["dJ_dsigma_N"]
            out["terminal_vs_endpoint_py_S2_rel"] = abs(t["mmd"]["dJ_dsigma_N"] - e) / abs(e)
        else:
            e = endpoint.sensitivity(bb, saved, N, 500)["S2"]["dJ_dsigma_N"]
            out["terminal_vs_endpoint_py_S2_rel"] = abs(t["mmd"]["dJ_dsigma_N"] - e) / abs(e)
        out["analyze_summary"] = dict(heldout=a["heldout"], cancellation_ratio={k: a["cancellation"][k]["all"]["ratio"] for k in ("mse", "mmd")},
                                      excluded=a.get("excluded", {}).get("aggregate"), output_stats=a["output_stats"], seconds=a["seconds"])
    if fp64:
        bb.net.float()
    return out


def spread_vs_feedback() -> dict:
    """analysis.spread on the stored per-sample gradients of analytic/feedback vs its results.json (q1_test, trained)."""
    res, out = json.load(open(ROOT / "analytic/feedback/results.json")), {}
    for tag in ("sit_g1375c4_s_mse_N4", "sit_g1375c4_s_mmd_N4"):
        g = torch.load(ROOT / f"analytic/feedback/runs/{tag}_grads_trained.pt")["test"]["grad"].double().numpy()
        s, r = analysis.spread(g), res[tag]["trained"]["q1_test"]
        out[tag] = dict(ratio=s["ratio"], ratio_results_json=r["ratio"], var_fraction=s["var_fraction"], var_fraction_results_json=r["var_fraction"],
                        identical=s["ratio"] == r["ratio"] and s["var_fraction"] == r["var_fraction"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="toy_moons_flow,toy_moons_diffusion")
    ap.add_argument("--arms", default="A1,A2,S3")
    args = ap.parse_args()
    torch.set_num_threads(8)
    results = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    results["spread_vs_feedback"] = spread_vs_feedback()
    print(json.dumps(results["spread_vs_feedback"]), flush=True)
    for m in args.models.split(","):
        bb = backbones.load(m)
        s3 = TOY.parent.parent.parent / "cfg_ablation/checks/toy" / f"{m}_S3_N4.json"
        if not s3.exists():
            point, summary = shooting.learn_space(bb, 4, 123, "S3_unrestricted_weights", steps=100)
            control_spaces.save(s3, point, model=m, **summary)
        for arm, path in (("A1", TOY / f"{m}_A1_N4.json"), ("A2", TOY / f"{m}_A2_N4.json"), ("S3", s3)):
            if arm not in args.arms.split(","):
                continue
            saved = json.loads(path.read_text())
            for fp64 in (False, True):
                key = f"{m}_{arm}_{'fp64' if fp64 else 'fp32'}"
                results[key] = check(bb, saved, fp64)
                print(key, json.dumps({k: v for k, v in results[key].items() if k != "analyze_summary"}), flush=True)
                Path(args.out).write_text(json.dumps(results, indent=1))
    Path(args.out).write_text(json.dumps(results, indent=1))
