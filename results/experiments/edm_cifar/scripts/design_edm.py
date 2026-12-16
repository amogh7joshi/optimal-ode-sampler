"""Design the optimal-control few-step EDM solver (port of SiT controlled/design2.py to the data-prediction Adams form in oc_edm.py).
Objectives: mse (terminal MSE to the Heun-500 reference) | mse_mmd (MSE + lam x MMD^2 of DINOv2 features vs the teacher bank) | mmd.
Init: ddim (EDM rho-7 grid) | ddimlsnr (logSNR-uniform grid) | dpm2m / dpm3m (DPM-Solver++(2M/3M) weights, logSNR grid) | ctl:<control name>.
Controls: --xi learns per-step evaluation-time offsets (F1); --family dss = full history (F2). Running costs (--run-cost r1|r2, --costate) are added to the
terminal objective with weight lam_run / (init val value); selection stays on the terminal val objective.
Adam through the unrolled rollout (grad checkpointing), time budget, best-on-validation (init included). Writes controls/<name>.json."""
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import tyro
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402

DEV = "cuda"
DINOV2_HUB_DIR = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
VGG_CKPT = "/home/aj0699/.cache/torch/hub/checkpoints/vgg16-397923af.pth"
VGG_TAPS = (3, 8, 15, 22, 29)


@dataclass
class Args:
    name: str = ""
    n: int = 5
    init: str = "ddim"
    objective: str = "mse"
    family: str = "ours3"
    lam: float = 10.0
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 1200.0
    seed: int = 123
    batch: int = 256
    val_every: int = 10
    refs_dir: str = str(oc_edm.REFS)
    bank: str = "bank"
    out_dir: str = str(oc_edm.CONTROLS)
    xi: bool = False
    lr_xi: float = 0.02
    run_cost: str = ""
    lam_run: float = 1.0
    lam_run_select: str = ""
    costate: bool = False
    costate_every: int = 50
    mb_bank: int = 64
    variants: bool = False
    ema_decay: float = 0.95
    snap_iters: str = '30'
    feat: str = "dino"


def write_variant(res, out_dir, tag, w, C, xi):
    """Sibling control <name>_<tag>.json with the given controls (test metrics belong to the best iterate and are dropped)."""
    sig = oc_edm.sigmas_from_w(w)
    v = {k: x for k, x in res.items() if not k.startswith('test_') and k != 'log'}
    v.update(name=f"{res['name']}_{tag}", variant=tag, dt=torch.softmax(w, 0).tolist(), sigmas=sig.tolist(), C=C.tolist())
    if xi is not None:
        v.update(xi=xi.tolist(), eval_sigmas=(sig[:-1] * xi.exp()).tolist())
    json.dump(v, open(f"{out_dir}/{v['name']}.json", 'w'), indent=1)


class VGGFeat(torch.nn.Module):
    """VGG16 LPIPS-style features at native resolution (relu1_2..relu5_3, channel-normalised, mean-pooled, concat, L2-normalised, float64)."""

    def __init__(self):
        super().__init__()
        net = torchvision.models.vgg16()
        net.load_state_dict(torch.load(VGG_CKPT, map_location="cpu", weights_only=True))
        self.layers = net.features[:VGG_TAPS[-1] + 1].eval().requires_grad_(False)

    def forward(self, h):
        outs = []
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i in VGG_TAPS:
                outs.append(F.normalize(h, dim=1, eps=1e-10).mean((2, 3)))
        return F.normalize(torch.cat(outs, 1).double(), dim=-1)


def load_dino(feat="dino"):
    if feat == "vgg":
        return VGGFeat().to(DEV)
    net = torch.hub.load(DINOV2_HUB_DIR, "dinov2_vitb14", source="local", pretrained=True).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def dino_feats(dino, x):
    """L2-normalised DINOv2 CLS features of EDM images x in [-1, 1]: clamp to [0, 1], 224 bicubic antialiased, ImageNet mean/std."""
    img = ((x + 1) / 2).clamp(0, 1)
    if isinstance(dino, VGGFeat):
        return dino((img - MEAN.to(img.device)) / STD.to(img.device))
    img = F.interpolate(img, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
    img = (img - MEAN.to(img.device)) / STD.to(img.device)
    return F.normalize(dino(img).float(), dim=-1)


@torch.no_grad()
def feats_nograd(dino, x, chunk=100):
    return torch.cat([dino_feats(dino, x[i:i + chunk]) for i in range(0, len(x), chunk)])


def mmd2(a, b):
    """Unbiased squared MMD with the KID kernel (a.b / d + 1)^3."""
    d = a.shape[1]
    kaa = (a @ a.T / d + 1) ** 3
    kbb = (b @ b.T / d + 1) ** 3
    kab = (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


@torch.no_grad()
def sample(net, noise, sig, C, batch, xi=None):
    return torch.cat([oc_edm.rollout(net, noise[i:i + batch], sig, C, xi=xi) for i in range(0, len(noise), batch)])


def residual_std(x, d):
    """Distribution-level noise estimate: batch mean of the per-sample std of x - D(x, s)."""
    return (x - d).flatten(1).std(1).mean()


def running_cost(kind, net, dino, xs, ds, se, bank_imgs, mb_bank, gen, weights, grad):
    """sum_{k=1..n-1} a_k c_k over intermediate states; bank side b + s_k eps (fresh eps from gen) is detached; s_k = evaluation sigma.
    r1: c_k = MMD^2(DINOv2(D(x_k, s_k)), DINOv2(D(b + s_k eps, s_k))).  r2: c_k = (log residual_std(x_k, D_k) - log residual_std(b + s_k eps, D(b + s_k eps, s_k)))^2."""
    total = 0.0
    for k in range(1, len(xs)):
        s = se[k].detach()
        with torch.no_grad():
            b = bank_imgs[torch.randint(len(bank_imgs), (mb_bank,), generator=gen, device=bank_imgs.device)]
            xb = b + s * torch.randn(b.shape, generator=gen, device=b.device)
            db = oc_edm.denoise(net, xb, s)
        if kind == "r1":
            fs = checkpoint(dino_feats, dino, ds[k], use_reentrant=False) if grad else feats_nograd(dino, ds[k])
            c = mmd2(fs, feats_nograd(dino, db))
        elif kind == "r2":
            c = (residual_std(xs[k], ds[k]).log() - residual_std(xb, db).log()) ** 2
        else:
            raise ValueError(kind)
        total = total + weights[k - 1] * c
    return total


def costate_weights(net, latents, sig, C, xi, terminal_loss):
    """R3: a_k = g_k / mean_k g_k, g_k = batch mean of per-sample ||dJ_terminal/dx_k|| (k = 1..n-1) at the current detached controls."""
    lat = latents.clone().requires_grad_(True)
    z, xs, _, _ = oc_edm.rollout(net, lat, sig, C, grad=True, xi=xi, trace=True)
    gs = torch.autograd.grad(terminal_loss(z), xs[1:])
    g = torch.stack([gk.flatten(1).norm(dim=1).mean() for gk in gs])
    return (g / g.mean()).detach()


def select_lam_run(names, out_dir):
    """lam_run of the candidate control with the lowest terminal val objective (val_best; same init and norm across candidates)."""
    cands = [json.load(open(f"{out_dir}/{c}.json")) for c in names.split(",")]
    best = min(cands, key=lambda p: p["val_best"])
    return best["lam_run"], {p["name"]: p["val_best"] for p in cands}


def main(args: Args):
    t_start = time.time()
    name = args.name or f"{args.init.replace(':', '-')}_{args.objective}_N{args.n}"
    torch.manual_seed(args.seed)
    lam_sweep = None
    if args.lam_run_select:
        args.lam_run, lam_sweep = select_lam_run(args.lam_run_select, args.out_dir)
        print(f"{name} lam_run={args.lam_run} selected on val from {lam_sweep}", flush=True)
    net = ec.load_net()
    for p in net.parameters():
        p.requires_grad_(False)
    cal, val = torch.load(f"{args.refs_dir}/calib.pt"), torch.load(f"{args.refs_dir}/val.pt")
    noise, ref = cal["noise"].to(DEV), cal["ref"].to(DEV)
    vn, vr = val["noise"].to(DEV), val["ref"].to(DEV)
    use_mmd, use_mse = "mmd" in args.objective, args.objective.startswith("mse")
    bank_path = Path(f"{args.refs_dir}/{args.bank}.pt")
    dino = bank = None
    if use_mmd or bank_path.exists():
        dino = load_dino(args.feat)
        bank_ref = torch.load(bank_path)["ref"]
        bank = feats_nograd(dino, bank_ref.to(DEV))
        bank_imgs = bank_ref.to(DEV)
    M = oc_edm.mask(args.family, args.n)
    w0, C0 = oc_edm.init_params(args.init, args.n)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    groups = [{"params": [w], "lr": args.lr_h}, {"params": [Cf], "lr": args.lr_c}]
    xi = None
    if args.xi:
        xi = torch.tensor(oc_edm.init_xi(args.init, args.n), dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({"params": [xi], "lr": args.lr_xi})
    opt = torch.optim.Adam(groups)

    def terms(z, r, feats):
        out = {}
        if use_mse:
            out["mse"] = (z - r).pow(2).mean()
        if use_mmd:
            out["mmd"] = mmd2(feats, bank)
        return out

    def val_terms(wd, Cd, xd=None):
        z = sample(net, vn, oc_edm.sigmas_from_w(wd), Cd, args.batch, xd)
        return {k: float(v) for k, v in terms(z, vr, feats_nograd(dino, z) if use_mmd else None).items()}

    def xi_detached():
        return None if xi is None else xi.detach().clone()

    v0 = val_terms(w.detach(), (Cf * M).detach(), xi_detached())
    norm = {k: max(abs(v), 1e-8) for k, v in v0.items()}

    def combine(tm):
        return sum((args.lam if k == "mmd" and len(tm) > 1 else 1.0) * v / norm[k] for k, v in tm.items())

    rc_w = torch.ones(args.n - 1, device=DEV)
    run_val0 = run_norm = None
    run_log = []
    if args.run_cost:
        rgen = torch.Generator(device=DEV).manual_seed(args.seed + 1)
        if args.costate:
            idx = torch.randperm(len(noise), generator=torch.Generator().manual_seed(args.seed + 2))[:args.mb].to(DEV)
            rc_w = costate_weights(net, noise[idx], oc_edm.sigmas_from_w(w.detach()), (Cf * M).detach(), xi_detached(),
                                   lambda z: combine(terms(z, ref[idx], checkpoint(dino_feats, dino, z, use_reentrant=False) if use_mmd else None)))
        with torch.no_grad():
            _, vxs, vds, vse = oc_edm.rollout(net, vn, oc_edm.sigmas_from_w(w.detach()), (Cf * M).detach(), xi=xi_detached(), trace=True)
            run_val0 = float(running_cost(args.run_cost, net, dino, vxs, vds, vse, bank_imgs, len(vn), torch.Generator(device=DEV).manual_seed(args.seed + 3), rc_w, False))
        run_norm = max(abs(run_val0), 1e-8)
        print(f"{name} run_cost={args.run_cost} costate={args.costate} lam_run={args.lam_run} val_init={run_val0:.6g} weights={rc_w.tolist()}", flush=True)

    best = (combine(v0), v0, w.detach().clone(), (Cf * M).detach().clone(), 0, xi_detached())
    log = [(0, None, v0)]
    print(f"{name} init val={best[0]:.4f} {v0}", flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    t0, it = time.time(), 0
    snaps, snap_store, ema = {int(x) for x in args.snap_iters.split(',') if x}, {}, None
    while time.time() - t0 < args.budget_s:
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        if args.run_cost and args.costate and it > 0 and it % args.costate_every == 0:
            rc_w = costate_weights(net, noise[idx], oc_edm.sigmas_from_w(w.detach()), (Cf * M).detach(), xi_detached(),
                                   lambda z: combine(terms(z, ref[idx], checkpoint(dino_feats, dino, z, use_reentrant=False) if use_mmd else None)))
            opt.zero_grad(set_to_none=True)
        out = oc_edm.rollout(net, noise[idx], oc_edm.sigmas_from_w(w), Cf * M, grad=True, xi=xi, trace=bool(args.run_cost))
        z = out[0] if args.run_cost else out
        tm = terms(z, ref[idx], checkpoint(dino_feats, dino, z, use_reentrant=False) if use_mmd else None)
        loss = combine(tm)
        if args.run_cost:
            rc = running_cost(args.run_cost, net, dino, out[1], out[2], out[3], bank_imgs, args.mb_bank, rgen, rc_w, True)
            loss = loss + args.lam_run * rc / run_norm
        loss.backward()
        opt.step()
        if args.variants:
            cur = [w.detach(), (Cf * M).detach()] + ([xi.detach()] if xi is not None else [])
            ema = [c.clone() for c in cur] if it == 0 else [args.ema_decay * e + (1 - args.ema_decay) * c for e, c in zip(ema, cur)]
            if it + 1 in snaps:
                snap_store[it + 1] = [c.clone() for c in cur]
        it += 1
        last = time.time() - t0 >= args.budget_s
        if it % args.val_every == 0 or last:
            wd, Cd, xd = w.detach().clone(), (Cf * M).detach().clone(), xi_detached()
            vt = val_terms(wd, Cd, xd)
            score = combine(vt)
            log.append((it, float(loss), vt))
            if args.run_cost:
                run_log.append((it, float(rc), rc_w.tolist()))
            print(f"{name} it={it} loss={float(loss):.4f} val={score:.4f} {vt}{f' run={float(rc):.4g}' if args.run_cost else ''} {time.time() - t0:.0f}s", flush=True)
            if score < best[0]:
                best = (score, vt, wd, Cd, it, xd)
    score, vbest, wd, Cd, best_it, xd = best
    sig = oc_edm.sigmas_from_w(wd)
    test = torch.load(f"{args.refs_dir}/test.pt")
    z = sample(net, test["noise"].to(DEV), sig, Cd, args.batch, xd)
    test_mse = float((z - test["ref"].to(DEV)).pow(2).mean())
    test_mmd = float(mmd2(feats_nograd(dino, z), bank)) if bank is not None else None
    gpu_min = (time.time() - t_start) / 60
    parent_gpu = json.load(open(oc_edm.CONTROLS / f"{args.init[4:]}.json"))["gpu_min_total"] if args.init.startswith("ctl:") else 0.0
    res = dict(name=name, family=args.family, n=args.n, init=args.init, objective=args.objective, lam=args.lam, mb=args.mb, lr_h=args.lr_h, lr_c=args.lr_c,
               seed=args.seed, budget_s=args.budget_s, iters=it, best_it=best_it, val_best=score, val_best_raw=vbest, val_init_raw=v0, norm=norm,
               n_params=int(args.n + M.sum().item() + (args.n if args.xi else 0)), dt=torch.softmax(wd, 0).tolist(), sigmas=sig.tolist(), C=Cd.tolist(),
               test_mse=test_mse, test_mmd_teacher=test_mmd, gpu_min=gpu_min, gpu_min_total=gpu_min + parent_gpu,
               calib_n=len(noise), val_n=len(vn), teacher=oc_edm.TEACHER, teacher_nfe_per_sample=oc_edm.TEACHER_NFE,
               teacher_samples=len(noise) + len(vn) + (len(bank) if use_mmd or args.run_cost else 0), refs_dir=args.refs_dir, feat=args.feat, log=log)
    if args.xi:
        res.update(xi=xd.tolist(), lr_xi=args.lr_xi, eval_sigmas=(sig[:-1] * xd.exp()).tolist())
    if args.run_cost:
        nb = (args.n - 1) * args.mb_bank
        res.update(run_cost=args.run_cost, lam_run=args.lam_run, lam_run_select=lam_sweep, costate=args.costate, costate_every=args.costate_every, mb_bank=args.mb_bank,
                   run_val_init=run_val0, run_norm=run_norm, selection="terminal val objective only (running cost excluded)",
                   cost_extra_nfe_per_iter=nb + ((args.n * args.mb) / args.costate_every if args.costate else 0),
                   cost_extra_dino_imgs_per_iter=(nb + (args.n - 1) * args.mb) if args.run_cost == "r1" else 0, run_log=run_log)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(f"{args.out_dir}/{name}.json", "w"), indent=1)
    if args.variants:
        write_variant(res, args.out_dir, 'final', w.detach(), (Cf * M).detach(), None if xi is None else xi.detach())
        write_variant(res, args.out_dir, 'ema', ema[0], ema[1], ema[2] if xi is not None else None)
        for k, c in snap_store.items():
            write_variant(res, args.out_dir, f'it{k}', c[0], c[1], c[2] if xi is not None else None)
    print(f"{name} best_it={best_it}/{it} test_mse={test_mse:.5f} test_mmd={test_mmd} sigmas={[round(s, 4) for s in res['sigmas']]} gpu_min={gpu_min:.1f}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
