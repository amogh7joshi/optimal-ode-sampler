"""Forward and gradient equivalence of the velocity_form path (src/velocity_form.py, src/control_spaces.py) against the
original implementations, inclusion checks, and the S2 training-trajectory comparison.

python results/experiments/control_spaces/equivalence.py cpu              # float64: toys + backbone-frame surrogates; fp32 CPU real nets (small)
python results/experiments/control_spaces/equivalence.py gpu --model sit  # fp32, TF32 off, real network, all controls of the model

Original paths: tableau controls through shooting.generate (tableau.rollout); S2 coordinates through tableau.Tableau.build;
historical restricted-history controls through results/experiments/edm2_img512/scripts/oc_edm2.py (rollout,
sigmas_from_w, mask). Gradients are of L = sum(R * samples) for a fixed random R, w.r.t. the original control coordinates.
Errors: max |new - ref| and that over max |ref|.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import baselines  # noqa: E402
import control_spaces as cs  # noqa: E402
import shooting  # noqa: E402
import tableau  # noqa: E402
import velocity_form as vform  # noqa: E402

EXP, OUT = ROOT / "results" / "experiments", Path(__file__).resolve().parent
HIST = EXP / "edm2_img512"
sys.path.insert(0, str(HIST / "scripts"))
FLOW_BASELINES, EDM_BASELINES = ("ab1", "ab2", "ab3", "ab4", "dpmpp2m", "unipc3"), ("euler", "ipndm", "dpmpp2m", "dpmpp3m", "unipc3")


# ---------------------------------------------------------------- backbones

class Toy64(backbones.Toy2D):
    """Toy2D with its denoiser in the input dtype (Toy2D casts sigma to float32), for float64 checks."""

    def __init__(self, name):
        super().__init__(name)
        self.net = self.net.double().cpu()
        self.device = "cpu"

    def denoise(self, u, sigma, y):
        s = torch.as_tensor(sigma, dtype=u.dtype, device=u.device)
        if self.kind == "flow":
            t = 1 / (1 + s)
            return t * u + (1 - t) * self.net(t * u, t.expand(u.shape[0]))
        cs_, co, ci = 1 / (s**2 + 1), s / (s**2 + 1).sqrt(), 1 / (s**2 + 1).sqrt()
        return cs_ * u + co * self.net(ci * u, (s.log() / 4).expand(u.shape[0]))


class Surrogate:
    """Smooth nonlinear float64 denoiser in a backbone's frame (grid, a0, a_end, sample_from), channel-mixing."""

    def __init__(self, frame: str, channels: int = 4):
        self.flow = frame == "flow"
        proto = backbones.LatentFlow if self.flow else backbones.Backbone
        self.a0, self.a_end, self.device = proto.a0, proto.a_end, "cpu"
        g = torch.Generator().manual_seed(7)
        self.M = torch.randn(channels, channels, generator=g, dtype=torch.float64) / channels**0.5
        self.b = torch.randn(channels, generator=g, dtype=torch.float64)

    def grid(self, n):
        return (backbones.LatentFlow.grid if self.flow else backbones.Backbone.grid)(self, n)

    def denoise(self, u, sigma, y):
        s = torch.as_tensor(sigma, dtype=u.dtype)
        ci = 1 / (1 + s**2).sqrt()
        h = torch.einsum("ij,bjhw->bihw", self.M, ci * u) + 0.3 * self.b.view(1, -1, 1, 1) * s.log()
        return u / (1 + s**2) + s * ci * torch.tanh(h)

    def sample_from(self, u, a_end):
        return u / (1 + a_end) if self.flow else u


def real_backbone(name: str, device: str):
    """sit / edm2 without the VAE (not needed: gradients are taken of latents)."""
    sys.modules.setdefault("flash_attn", None)
    if name == "sit":
        bb = backbones.LatentFlow.__new__(backbones.LatentFlow)
        backbones.Backbone.__init__(bb, "sit")
        bb.guidance, bb.net = 1.375, bb.load_sit().to(device).eval().requires_grad_(False)
    else:
        bb = backbones.Edm2.__new__(backbones.Edm2)
        backbones.Backbone.__init__(bb, "edm2")
        os.environ.setdefault("DNNLIB_CACHE_DIR", str(backbones.WEIGHTS / "edm2" / "cache"))
        sys.path.insert(0, str(backbones.THIRD_PARTY / "edm2"))
        with open(backbones.WEIGHTS / "edm2" / "edm2-img512-s-2147483-0.025.pkl", "rb") as f:
            bb.net = pickle.load(f)["ema"].to(device).eval().requires_grad_(False)
        with open(backbones.WEIGHTS / "edm2" / "edm2-img512-xs-uncond-2147483-0.025.pkl", "rb") as f:
            bb.guide = pickle.load(f)["ema"].to(device).eval().requires_grad_(False)
        for m in (bb.net, bb.guide):
            m.use_fp16 = False  # fp32 check; production EDM2 runs its U-Net in fp16 on GPU
        bb.guidance = 1.4
    bb.device = device
    return bb


# ---------------------------------------------------------------- comparisons

def err(ref: torch.Tensor, new: torch.Tensor) -> tuple[float, float]:
    d = float((new - ref).abs().max())
    return d, d / max(float(ref.abs().max()), 1e-300)


def compare(ref_fn, new_fn, leaves: list[torch.Tensor]) -> dict:
    """Forward and gradient (of sum(R * x)) errors of new_fn against ref_fn, both functions of leaves.

    For float32 leaves also the round-off floor: ref_fn against itself with every control moved by one float32 ulp."""
    xs, gs, R = [], [], None
    floor = leaves[0].dtype == torch.float32
    for i, fn in enumerate((ref_fn, new_fn, ref_fn) if floor else (ref_fn, new_fn)):
        saved = [p.detach().clone() for p in leaves]
        if i == 2:
            with torch.no_grad():
                for p in leaves:
                    sign = torch.randint(0, 2, p.shape, generator=torch.Generator().manual_seed(11)).to(p) * 2 - 1
                    p.mul_(1 + sign * 2.0 ** -23)
        for p in leaves:
            p.grad = None
        x = fn()
        if R is None:
            R = torch.randn(x.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64).to(x)
        (x * R).sum().backward()
        xs.append(x.detach())
        gs.append(torch.cat([p.grad.flatten() for p in leaves]))
        with torch.no_grad():
            for p, v in zip(leaves, saved):
                p.copy_(v)
    (fa, fr), (ga, gr) = err(xs[0], xs[1]), err(gs[0], gs[1])
    out = dict(fwd_abs=fa, fwd_rel=fr, grad_abs=ga, grad_rel=gr)
    if floor:
        (fa, fr), (ga, gr) = err(xs[0], xs[2]), err(gs[0], gs[2])
        out.update(floor_fwd_rel=fr, floor_grad_rel=gr)
    return out


def leaf(v, dtype, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(v, np.float64), dtype=dtype, device=device).clone().requires_grad_()


def tableau_check(bb, a, B, s, z, y, dtype) -> dict:
    """(a, B[, s]) leaves: shooting.generate (tableau.rollout) vs velocity_form via denoiser_to_velocity."""
    a, B = leaf(a, dtype, z.device), leaf(B, dtype, z.device)
    s = None if s is None else leaf(s, dtype, z.device)
    return compare(lambda: shooting.generate(bb, a, B, z, y, s=s),
                   lambda: vform.generate(bb, vform.denoiser_to_velocity(a, B, s), z, y), [a, B] + ([] if s is None else [s]))


def rowsums_ok(a, B, tol=1e-6) -> bool:
    a, B = np.asarray(a, np.float64), np.asarray(B, np.float64)
    return bool(np.abs(B.sum(1) - (1 - a / a[0])).max() < tol)


def s2_check(bb, a, B, z, y, dtype) -> dict:
    """S2 coordinates (log a, free B): Tableau.build + tableau.rollout vs S2FullHistory through velocity_form."""
    point = cs.S2FullHistory(a, B, dtype, z.device)
    return compare(lambda: shooting.generate(bb, *point.tab.build(dtype), z, y), lambda: point.generate(bb, z, y), point.parameters())


def s1_point(saved: dict, dtype, device) -> cs.S1RestrictedHistory:
    """S1 point of a historical oc_edm2 control: fixed endpoint (softmax logits w = log dt) or free terminal (log sigma)."""
    free = bool(saved.get("free_end"))
    if free:
        return cs.S1RestrictedHistory.from_levels(saved["sigmas"], saved["C"], False, dtype=dtype, device=device)
    return cs.S1RestrictedHistory(80.0, 0.002, np.log(saved["dt"]), saved["C"], True, dtype, device)


def s1_check(bb, saved: dict, z, y, dtype, real: bool) -> dict:
    """Historical oc_edm2.rollout (with its sigmas_from_w and mask) vs S1RestrictedHistory through velocity_form."""
    import oc_edm2 as oc

    assert saved.get("xi") is None and saved.get("cfg_w") is None and saved.get("family", "ours3") == "ours3"
    point, n = s1_point(saved, dtype, z.device), saved["n"]
    p = point.params
    mask = oc.mask(n, z.device).to(dtype)
    sig = (lambda: oc.sigmas_from_w(p["w"])) if point.fixed_endpoint else (lambda: torch.cat([p["log_a"].new_full((1,), point.a0), p["log_a"].exp()]))
    oc.guided = getattr(oc, "original_guided", oc.guided)
    oc.original_guided = oc.guided
    if real:
        net, gnet, w, labels = bb.net, bb.guide, bb.guidance, torch.nn.functional.one_hot(y, 1000).float()
    else:
        oc.guided = lambda net, gnet, w, x, s, labels: bb.denoise(x, s, None)
        net = gnet = labels = None
        w = 1.0
    out = compare(lambda: oc.rollout(net, gnet, w, z, labels, sig(), p["C"] * mask), lambda: point.generate(bb, z, y), point.parameters())
    stored = torch.tensor(saved["sigmas"], dtype=torch.float64)
    out["stored_sigma_rel"] = float(((point.levels().double().cpu() - stored) / stored).abs().max())
    return out


# ---------------------------------------------------------------- control sets

def final_ours(model: str | None = None) -> list[str]:
    files = sorted(glob.glob(str(EXP / "final_ours" / "**" / "controls" / "*.json"), recursive=True))
    if model is None:
        return files
    frame = "flow" if model in ("sit", "flowdcn") else "ve"
    keep = []
    for f in files:
        rel = os.path.relpath(f, EXP / "final_ours")
        a0 = json.loads(Path(f).read_text())["a"][0]
        if model in rel.split("/") and ("flow" if a0 > 1e3 else "ve") == frame:
            keep.append(f)
    return keep


def historical_s1() -> list[str]:
    names = ["mmd_N4", "mmd_N6"] + [f"freeend_N{n}_s{s}" for n in (4, 6) for s in (123, 124, 125)]
    return [str(HIST / "controls" / f"{k}.json") for k in names]


def summarize(rows: list[dict]) -> dict:
    keys = ("fwd_abs", "fwd_rel", "grad_abs", "grad_rel", "floor_fwd_rel", "floor_grad_rel")
    return dict(count=len(rows), **{k: max(r[k] for r in rows) for k in keys if k in rows[0]})


def frame_of(a0: float) -> str:
    return "flow" if a0 > 1e3 else "ve"


def run_cpu() -> dict:
    torch.set_num_threads(16)
    f64, table, details, extra = torch.float64, {}, {}, {}
    g = torch.Generator().manual_seed(0)

    def add(name, rows):
        table[name] = summarize(rows)
        details[name] = rows
        print(f"{name:70s} {json.dumps(table[name])}", flush=True)

    # toys, float64, real toy networks
    toys = {}
    for f in sorted(glob.glob(str(EXP / "toy2d_src" / "toy_*"))):
        name = Path(f).name
        toys[name] = Toy64(name)
    zt = torch.randn(512, 2, generator=g, dtype=f64)
    rows, rows2 = [], []
    for name, bb in toys.items():
        c = json.loads((EXP / "toy2d_src" / name / "N4_s123.json").read_text())
        rows.append(dict(control=f"{name}/N4_s123", **tableau_check(bb, c["a"], c["B"], None, zt, None, f64)))
        rows2.append(dict(control=f"{name}/N4_s123", **s2_check(bb, c["a"], c["B"], zt, None, f64)))
    add("toy2d_src N4_s123 paper solver, (a,B) leaves [float64 CPU]", rows)
    add("toy2d_src N4_s123 paper solver, S2 coords (log a, free B) [float64 CPU]", rows2)
    rows = []
    for name, bb in toys.items():
        for nfe in (4, 6):
            for m in EDM_BASELINES:
                a, B = baselines.edm_tableau(m, nfe)
                rows.append(dict(control=f"{name}/{m}_N{nfe}", **tableau_check(bb, a, B, None, zt, None, f64)))
    add("training-free baselines (edm_tableau) on toys [float64 CPU]", rows)
    rows, amed = [], []
    for f in sorted(glob.glob(str(EXP / "toy2d_src" / "*" / "*.ctl.json"))):
        c = json.loads(Path(f).read_text())
        if "a" not in c:
            amed.append(f)
            continue
        rows.append(dict(control=os.path.relpath(f, EXP), **tableau_check(toys[c["model"]], c["a"], c["B"], c["s"], zt, None, f64)))
    add("learned baselines with s (toy2d_src *.ctl.json) [float64 CPU]", rows)
    extra["learned_without_tableau"] = amed

    # surrogates in the backbone frames, float64: every final_ours control, the flow / EDM baselines, historical S1
    sur = dict(flow=Surrogate("flow"), ve=Surrogate("ve"))
    zs = torch.randn(2, 4, 8, 8, generator=g, dtype=f64)
    rows, rows2, sig_n = [], [], []
    for f in final_ours():
        c = json.loads(Path(f).read_text())
        bb, rel = sur[frame_of(c["a"][0])], os.path.relpath(f, EXP)
        rows.append(dict(control=rel, **tableau_check(bb, c["a"], c["B"], c.get("tau"), zs, None, f64)))
        if rowsums_ok(c["a"], c["B"]):
            rows2.append(dict(control=rel, **s2_check(bb, c["a"], c["B"], zs, None, f64)))
        else:
            sig_n.append(rel)
    add("final_ours/** paper-solver controls, (a,B[,tau]) leaves [float64 CPU, frame surrogate]", rows)
    add("final_ours/** paper-solver controls, S2 coords [float64 CPU, frame surrogate]", rows2)
    extra["final_ours_rowsum_violations"] = sig_n
    rows = []
    for nfe in (4, 6):
        for m in FLOW_BASELINES:
            a, B = baselines.flow_tableau(m, nfe, backbones.LatentFlow.a0)
            rows.append(dict(control=f"flow/{m}_N{nfe}", **tableau_check(sur["flow"], a, B, None, zs, None, f64)))
        for m in EDM_BASELINES:
            a, B = baselines.edm_tableau(m, nfe)
            rows.append(dict(control=f"edm/{m}_N{nfe}", **tableau_check(sur["ve"], a, B, None, zs, None, f64)))
    add("training-free baselines (flow_tableau, edm_tableau) [float64 CPU, frame surrogate]", rows)
    rows = [dict(control=os.path.relpath(f, EXP), **s1_check(sur["ve"], json.loads(Path(f).read_text()), zs, None, f64, False)) for f in historical_s1()]
    add("historical restricted history (edm2 mmd_N4/N6, freeend_*) vs oc_edm2.rollout [float64 CPU, VE surrogate]", rows)

    extra["inclusions"] = inclusions(toys, sur, zt, zs)
    extra["constraints"] = constraint_census()
    extra["training_trajectory"] = trajectory()
    extra["real_cpu_fp32"] = real_cpu(table, details)
    return dict(table=table, extra=extra, details=details)


def inclusions(toys, sur, zt, zs) -> dict:
    """Embed points of each space in the next ones; max |sample difference| to the point's own samples, and its constraints."""
    out = {}

    def chain(label, point, bb, z):
        x = point.generate(bb, z, None).detach()
        res, p = [], point
        while True:
            res.append(dict(space=p.name, max_abs=float((p.generate(bb, z, None).detach() - x).abs().max()),
                            constraints=vform.constraints(p.velocity().to(torch.float64), 1e-9)))
            if p.name == cs.SPACES[-1]:
                break
            p = p.embed(bb)
        out[label] = res

    f64 = torch.float64
    for f in historical_s1()[:2] + historical_s1()[2:3]:
        saved = json.loads(Path(f).read_text())
        chain(f"S1 {Path(f).stem} -> S4 (VE surrogate)", s1_point(saved, f64, "cpu"), sur["ve"], zs)
    for name in ("toy_checkerboard_flow", "toy_eight_gaussians_diffusion"):
        c = json.loads((EXP / "toy2d_src" / name / "N4_s123.json").read_text())
        chain(f"S2 toy2d_src/{name}/N4_s123 -> S4", cs.S2FullHistory(c["a"], c["B"], f64), toys[name], zt)
    for f in (final_ours("sit")[0], final_ours("edm2")[0]):
        c = json.loads(Path(f).read_text())
        chain(f"S2 {os.path.relpath(f, EXP)} -> S4 ({frame_of(c['a'][0])} surrogate)", cs.S2FullHistory(c["a"], c["B"], f64), sur[frame_of(c["a"][0])], zs)
    rng = np.random.default_rng(1)
    for frame in ("flow", "ve"):
        p3 = cs.S3UnrestrictedWeights.euler(sur[frame], 4, f64)
        with torch.no_grad():
            for v in p3.parameters():
                v.add_(0.05 * torch.tensor(rng.standard_normal(v.shape)))
        chain(f"S3 random point -> S4 ({frame} surrogate, terminal {'free' if p3.free_terminal else 'fixed'})", p3, sur[frame], zs)
    # Euler / DDIM: one point, identical in all four spaces
    for label, bb, z in (("toy_checkerboard_flow", toys["toy_checkerboard_flow"], zt), ("flow surrogate", sur["flow"], zs), ("VE surrogate", sur["ve"], zs)):
        for n in (4, 6):
            x = cs.S2FullHistory.euler(bb, n, f64).generate(bb, z, None).detach()
            diffs = {sp: float((cs.euler(sp, bb, n, False, f64).generate(bb, z, None).detach() - x).abs().max()) for sp in cs.SPACES}
            diffs["S1_restricted_history+fixed_endpoint"] = float((cs.euler(cs.SPACES[0], bb, n, True, f64).generate(bb, z, None).detach() - x).abs().max())
            out[f"Euler init N{n} on {label}: max |x - x_S2|"] = diffs
    for k, v in out.items():
        print(k, json.dumps(v)[:400], flush=True)
    return out


def constraint_census() -> dict:
    """How many controls of each set satisfy each named constraint (tol 1e-5)."""
    sets = {"final_ours": final_ours(), "toy2d_src N4_s123": sorted(glob.glob(str(EXP / "toy2d_src" / "*" / "N4_s123.json"))),
            "toy2d_src learned (*.ctl.json, with s)": [f for f in sorted(glob.glob(str(EXP / "toy2d_src" / "*" / "*.ctl.json"))) if "a" in json.loads(Path(f).read_text())]}
    out = {}
    for name, files in sets.items():
        counts = dict(total=len(files))
        for f in files:
            c = json.loads(Path(f).read_text())
            s = c.get("s", c.get("tau"))
            vf = vform.denoiser_to_velocity(*(torch.tensor(c[k], dtype=torch.float64) for k in ("a", "B")), None if s is None else torch.tensor(s, dtype=torch.float64))
            for k, ok in vform.constraints(vf, 1e-5).items():
                counts[k] = counts.get(k, 0) + ok
        out[name] = counts
    hist = {}
    for f in historical_s1():
        point = s1_point(json.loads(Path(f).read_text()), torch.float64, "cpu")
        vf = point.velocity()
        hist[Path(f).stem] = dict(vform.constraints(vf, 1e-9), fixed_endpoint=vform.fixed_endpoint(vf, 0.002, 1e-9), sigma_N=float(point.levels()[-1]))
    out["historical S1 (edm2_img512)"] = hist
    sig = {}
    for f in sorted(glob.glob(str(EXP / "final_ours" / "edm2" / "sigmaN" / "controls" / "sigN_epi*.json"))):
        c = json.loads(Path(f).read_text())
        a, B = np.array(c["a"]), np.array(c["B"])
        res = B.sum(1) - (1 - a / a[0])
        sig[Path(f).stem] = dict(a_N=a[-1], last_row_residual=res[-1], other_rows_max=float(np.abs(res[:-1]).max()), a_N_implied_by_B=float(a[0] * (1 - B[-1].sum())))
    out["sigN_epi"] = sig
    print(json.dumps(out, indent=1, default=float), flush=True)
    return out


def trajectory(steps: int = 20) -> dict:
    """shooting.learn (original tableau path) vs shooting.learn_space S2 (velocity_form) on toys, float32 as in training."""
    out = {}
    for name in ("toy_checkerboard_flow", "toy_eight_gaussians_diffusion"):
        bb = backbones.load(name)
        a, B, s_ref = shooting.learn(bb, 4, 123, steps=steps)
        point, s_new = shooting.learn_space(bb, 4, 123, "S2_full_history", steps=steps)
        d = point.denoiser()
        out[name] = dict(steps=steps, a=err(a, d.a.double()), B=err(B, d.B.double()), val_cost=(s_ref["val_cost"], s_new["val_cost"]),
                         val_cost_start=(s_ref["val_cost_start"], s_new["val_cost_start"]))
        print(name, json.dumps(out[name]), flush=True)
    return out


def real_cpu(table, details) -> dict:
    """A few controls on the real sit / edm2 networks, fp32 CPU, small batch."""
    f32, out = torch.float32, {}
    g = torch.Generator().manual_seed(5)
    bb = real_backbone("sit", "cpu")
    z, y = torch.randn(2, 4, 32, 32, generator=g), torch.tensor([207, 360])
    rows = []
    for f in [f for f in final_ours("sit") if "/sit/controls/" in f and "_s123" in f][:2]:
        c = json.loads(Path(f).read_text())
        rows.append(dict(control=os.path.relpath(f, EXP), kind="(a,B)", **tableau_check(bb, c["a"], c["B"], None, z, y, f32)))
        rows.append(dict(control=os.path.relpath(f, EXP), kind="S2", **s2_check(bb, c["a"], c["B"], z, y, f32)))
    a, B = baselines.flow_tableau("unipc3", 4, bb.a0)
    rows.append(dict(control="baseline unipc3 N4", kind="(a,B)", **tableau_check(bb, a, B, None, z, y, f32)))
    name = "sit: final_ours + unipc3 baseline [fp32 CPU, real net, batch 2]"
    table[name], details[name] = summarize(rows), rows
    print(name, json.dumps(rows), flush=True)
    del bb
    bb = real_backbone("edm2", "cpu")
    z, y = torch.randn(1, 4, 64, 64, generator=g), torch.tensor([207])
    rows = []
    for f in historical_s1()[:2]:
        rows.append(dict(control=os.path.relpath(f, EXP), kind="S1 vs oc_edm2", **s1_check(bb, json.loads(Path(f).read_text()), z, y, f32, True)))
    f = [f for f in final_ours("edm2") if "/edm2/controls/" in f and "N4_s123" in f][0]
    c = json.loads(Path(f).read_text())
    rows.append(dict(control=os.path.relpath(f, EXP), kind="S2", **s2_check(bb, c["a"], c["B"], z, y, f32)))
    name = "edm2: historical S1 N4/N6 + final_ours N4 [fp32 CPU, real net, batch 1]"
    table[name], details[name] = summarize(rows), rows
    print(name, json.dumps(rows), flush=True)
    return out


def run_gpu(model: str) -> dict:
    """All controls of one model on its real network, fp32 with TF32 off."""
    bb = real_backbone(model, "cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    f32, table, details = torch.float32, {}, {}
    g = torch.Generator().manual_seed(5)
    shape = (4, 32, 32) if model == "sit" else (4, 64, 64)
    z, y = torch.randn(4, *shape, generator=g).cuda(), torch.tensor([207, 360, 387, 974]).cuda()

    def add(name, rows):
        table[name], details[name] = summarize(rows), rows
        print(f"{name:70s} {json.dumps(table[name])}", flush=True)

    rows, rows2 = [], []
    for f in final_ours(model):
        c = json.loads(Path(f).read_text())
        rows.append(dict(control=os.path.relpath(f, EXP), **tableau_check(bb, c["a"], c["B"], c.get("tau"), z, y, f32)))
        if rowsums_ok(c["a"], c["B"]):
            rows2.append(dict(control=os.path.relpath(f, EXP), **s2_check(bb, c["a"], c["B"], z, y, f32)))
    add(f"{model} final_ours/** (a,B[,tau]) leaves [fp32 GPU, TF32 off]", rows)
    add(f"{model} final_ours/** S2 coords [fp32 GPU, TF32 off]", rows2)
    rows = []
    for nfe in (4, 6):
        for m in (FLOW_BASELINES if model == "sit" else EDM_BASELINES):
            a, B = baselines.flow_tableau(m, nfe, bb.a0) if model == "sit" else baselines.edm_tableau(m, nfe)
            rows.append(dict(control=f"{m}_N{nfe}", **tableau_check(bb, a, B, None, z, y, f32)))
    add(f"{model} training-free baselines [fp32 GPU, TF32 off]", rows)
    if model == "edm2":
        rows = [dict(control=os.path.relpath(f, EXP), **s1_check(bb, json.loads(Path(f).read_text()), z, y, f32, True)) for f in historical_s1()]
        add("edm2 historical restricted history vs oc_edm2.rollout [fp32 GPU, TF32 off]", rows)
    return dict(table=table, details=details)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("cpu", "gpu"))
    ap.add_argument("--model", choices=("sit", "edm2"))
    args = ap.parse_args()
    start = time.time()
    result = run_cpu() if args.mode == "cpu" else run_gpu(args.model)
    result["seconds"] = round(time.time() - start)
    out = OUT / (f"equivalence_{args.mode}" + (f"_{args.model}" if args.model else "") + ".json")
    out.write_text(json.dumps(result, indent=1, default=float))
    print(out)
