"""GPU checks of the CFG-ablation tooling (checks.sbatch). Modes:

backbone  sit_cfg1.375 == sit (data folder, velocity bitwise), sit_cfg<g> guidance / data folders, per-sample t == scalar t
          (bitwise), new LatentFlow.velocity == the previous formula t.expand(2n) (bitwise), at_guidance / nominal_guidance.
hist      (cwd results/experiments) the historical MSE loss of final_flow.design (termcost Bmsefree): tab_rollout +
          F.mse_loss on the first calib_s123 minibatch (randperm(1000, Generator(123))[:32]), norm = Euler-init MSE on val[:128].
src       the same through src (shooting.generate tableau path and the S2 velocity_form path; shooting.split_mse), vs hist.
grads     analysis.per_sample on SiT (n = 64, strict): mean_i g_i vs full-batch autograd (MSE, MMD), own coordinates vs autograd.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
E = ROOT / "results/experiments"
CTL = E / "final_ours/sit/termcost/controls/Bmsefree_N4_s123_ema.json"
MMD_CTL = E / "final_ours/sit/controls/B_N4_s123_ema.json"


def src_imports():
    sys.path.insert(0, str(ROOT / "src"))
    import analysis, backbones, control_spaces, shooting, tableau, velocity_form  # noqa: E401
    return analysis, backbones, control_spaces, shooting, tableau, velocity_form


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def backbone_mode() -> dict:
    analysis, backbones, *_ = src_imports()
    out = dict(nominal={n: backbones.nominal_guidance(n) for n in ("sit", "sit_cfg1.0", "sit_cfg1.375", "sit_cfg2.0", "sit_cfg3.0", "edm2", "toy_moons_flow")},
               at_guidance={f"sit@{g}": backbones.at_guidance("sit", g) for g in (None, 1.0, 1.375, 2.0, 3.0)})
    a, b = backbones.load("sit"), backbones.load("sit_cfg1.375")
    d = a.split("val")
    x, y = d["noise"][:16], d["label"][:16]
    t = torch.tensor(0.37, device="cuda")
    with torch.no_grad():
        va, vb = a.velocity(x, t, y), b.velocity(x, t, y)
        old = a.net(torch.cat([x, x]), t.expand(32), torch.cat([y, torch.full_like(y, 1000)])).chunk(2)
        old = old[1] + 1.375 * (old[0] - old[1])
        per = a.velocity(x, t.expand(16).clone(), y)
        col = a.velocity(x, t.expand(16).reshape(-1, 1, 1, 1).clone(), y)
        b.guidance = 1.0
        cond1 = b.velocity(x, t, y)
        cond_old = b.net(x, t.expand(16), y)
    out.update(data=dict(sit=str(a.data), sit_cfg1375=str(b.data)), guidance=dict(sit=a.guidance, sit_cfg1375=1.375),
               sit_vs_cfg1375_bitwise=bool(torch.equal(va, vb)), new_vs_old_formula_bitwise=bool(torch.equal(va, old)),
               per_sample_t_bitwise=bool(torch.equal(va, per)), per_sample_t_column_bitwise=bool(torch.equal(va, col)),
               g1_new_vs_old_bitwise=bool(torch.equal(cond1, cond_old)))
    del a, b
    torch.cuda.empty_cache()
    for g in ("1.0", "2.0", "3.0"):
        c = backbones.load(f"sit_cfg{g}")
        out[f"sit_cfg{g}"] = dict(guidance=c.guidance, data=str(c.data), exists=c.data.exists())
        del c
        torch.cuda.empty_cache()
    return out


def hist_mode(out_dir: Path) -> dict:
    os.chdir(E)
    sys.path.insert(0, str(E / "sit_xl2/final_ours/scripts"))
    import final_flow as ff
    net, vel = ff.load_net("sit")
    cal, val = ff.load_split("sit", "calib", 123), ff.load_split("sit", "val", 123)
    idx = torch.randperm(len(cal["noise"]), generator=torch.Generator().manual_seed(123))[:32]
    res, keep = dict(idx_first8=idx[:8].tolist()), {}
    with torch.no_grad():
        T = ff.Tableau(*ff.euler_tableau(4))
        vn, vy, vr = val["noise"][:128].cuda(), val["y"][:128].cuda(), val["ref"][:128].cuda()
        res["norm_euler_val128"] = float(((ff.tab_rollout(vel, net, vn, vy, *T.build()) - vr) ** 2).mean())
        z, y, r = cal["noise"][idx].cuda(), cal["y"][idx].cuda(), cal["ref"][idx].cuda()
        p = json.load(open(CTL))
        ctl = [torch.tensor(p[k], dtype=torch.float32, device="cuda") for k in ("a", "B", "tau")]
        for name, args in (("euler", T.build()), ("Bmsefree_N4_s123_ema", ctl)):
            x = ff.tab_rollout(vel, net, z, y, *args)
            res[f"mse_{name}"] = float(F.mse_loss(x, r))
            res[f"loss_{name}"] = res[f"mse_{name}"] / res["norm_euler_val128"]
            keep[name] = x.cpu()
            xv = torch.cat([ff.tab_rollout(vel, net, val["noise"][i:i + 128].cuda(), val["y"][i:i + 128].cuda(), *args) for i in (0, 128)])
            res[f"val256_mse_{name}"] = float(((xv - val["ref"].cuda()) ** 2).mean())
    keep.update(noise=cal["noise"][idx], label=cal["y"][idx], ref=cal["ref"][idx])
    torch.save(keep, out_dir / "hist_tensors.pt")
    return res


def src_mode(out_dir: Path) -> dict:
    analysis, backbones, control_spaces, shooting, tableau, vform = src_imports()
    bb = backbones.load("sit_cfg1.375")
    hist, keep = json.load(open(out_dir / "hist_mse.json")), torch.load(out_dir / "hist_tensors.pt")
    data, val = bb.split("calib_s123"), bb.split("val")
    gen = torch.Generator().manual_seed(123)
    idx = torch.randperm(len(data["noise"]), generator=gen)[:bb.train_batch].to(bb.device)
    z, y, r = data["noise"][idx], data["label"][idx], data["ref"][idx]
    res = dict(same_minibatch=bool(torch.equal(z.cpu(), keep["noise"]) and torch.equal(y.cpu(), keep["label"]) and torch.equal(r.cpu(), keep["ref"])))
    euler = tableau.Tableau(*tableau.ddim(bb.grid(4)), device="cuda")
    with torch.no_grad():
        a0, B0 = euler.build()
        euler_sample = lambda zz, yy: shooting.generate(bb, a0, B0, zz, yy)  # noqa: E731
        v128 = {k: v[:128] for k, v in val.items()}
        res["norm_src_val256"] = shooting.split_mse(bb, euler_sample, val)
        res["norm_src_val128"] = shooting.split_mse(bb, euler_sample, v128)
        res["norm_val128_rel_vs_hist"] = abs(res["norm_src_val128"] / hist["norm_euler_val128"] - 1)
        saved = json.load(open(CTL))
        a, B, _ = tableau.load(CTL)
        point = analysis.as_point(saved, "cuda")
        paths = dict(euler_tableau=(a0, B0, None), ctl_tableau=(a, B, None), ctl_S2_velocity_form=(None, None, analysis.detached(point.velocity())))
        for name, (aa, BB, vf) in paths.items():
            x = shooting.generate(bb, aa, BB, z, y) if vf is None else vform.generate(bb, vf, z, y)
            h = "euler" if name.startswith("euler") else "Bmsefree_N4_s123_ema"
            mse = float(F.mse_loss(x, r))
            res[name] = dict(mse=mse, mse_rel_vs_hist=abs(mse / hist[f"mse_{h}"] - 1), x_max_abs_diff_vs_hist=float((x.cpu() - keep[h]).abs().max()),
                             loss_norm128=mse / res["norm_src_val128"], loss_norm128_rel_vs_hist=abs(mse / res["norm_src_val128"] / hist[f"loss_{h}"] - 1),
                             loss_norm256=mse / res["norm_src_val256"])
            sample = (lambda zz, yy: shooting.generate(bb, aa, BB, zz, yy)) if vf is None else (lambda zz, yy: vform.generate(bb, vf, zz, yy))
            v = shooting.split_mse(bb, sample, val)
            res[name]["val256_mse"], res[name]["val256_mse_rel_vs_hist"] = v, abs(v / hist[f"val256_mse_{h}"] - 1)
    return res


def grads_mode() -> dict:
    analysis, backbones, control_spaces, shooting, tableau, vform = src_imports()
    import endpoint
    bb = backbones.load("sit_cfg1.375")
    endpoint.strict(bb)
    d = bb.split("test")
    n = 64
    noise, label, ref = d["noise"][:n], d["label"][:n], d["ref"][:n]
    cost, bank = bb.cost(), torch.load(bb.data / "bank.pt").cuda().double()
    out = {}
    for path in (MMD_CTL, CTL):
        saved = json.load(open(path))
        point = analysis.as_point(saved, "cuda")
        vf = analysis.detached(point.velocity())
        x = analysis.samples(bb, vf, noise, label, batch=32)
        _, lam = analysis.mmd_value(cost, bb, x, bank, grad=True)
        A, W, T = analysis.copies(vf, 16)
        with torch.no_grad():
            xc = analysis.rollout_copies(bb, A, W, T, noise[:16], label[:16])
        r = dict(rollout_copies_max_abs_diff=float((xc - x[:16]).abs().max()))
        Jac = analysis.jacobian(point)
        for obj in ("mse", "mmd"):
            g = analysis.per_sample(bb, vf, noise, label, ref, obj, 16, cost, lam)
            leaves = [v.detach().clone().requires_grad_() for v in (vf.alpha, vf.W, vf.t)]
            xs = torch.cat([vform.generate(bb, vform.VelocityForm(*leaves), noise[i:i + 16], label[i:i + 16], grad=True) for i in range(0, n, 16)])
            J = (xs.double() - ref.double()).square().mean() if obj == "mse" else cost.mmd(cost.features(bb, xs, grad=True).double(), bank)
            full = torch.cat([q.reshape(-1) for q in torch.autograd.grad(J, leaves)])
            params, masks = list(point.params.values()), list(analysis.free_entries(point).values())
            xs = torch.cat([point.generate(bb, noise[i:i + 16], label[i:i + 16], grad=True) for i in range(0, n, 16)])
            J = (xs.double() - ref.double()).square().mean() if obj == "mse" else cost.mmd(cost.features(bb, xs, grad=True).double(), bank)
            own = torch.cat([q.reshape(-1)[m.reshape(-1)] for q, m in zip(torch.autograd.grad(J, params), masks)])
            r[obj] = dict(mean_per_sample_vs_full_rel=rel(g.mean(0), full), own_coords_vs_autograd_rel=rel(g.mean(0) @ Jac, own),
                          ratio_n64=analysis.spread((g @ Jac).cpu().numpy())["ratio"])
        out[path.name] = r
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("backbone", "hist", "src", "grads"))
    ap.add_argument("--out-dir", default=str(E / "cfg_ablation/checks/gpu"))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = dict(backbone=backbone_mode, grads=grads_mode)[a.mode]() if a.mode in ("backbone", "grads") else (hist_mode if a.mode == "hist" else src_mode)(out_dir)
    name = dict(backbone="backbone.json", hist="hist_mse.json", src="mse_vs_hist.json", grads="grads.json")[a.mode]
    (out_dir / name).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
