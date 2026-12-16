"""DSS (official NeuralSolver recipe, softmax timedeltas) on EDM FFHQ-64 / AFHQv2-64, ported from edm2_img512/scripts/learned_edm2.py; DS env selects the dataset. Modes: gate, train, eval."""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


F = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(F / "scripts"))
import ffq  # noqa: E402

ec = ffq.ec
OC = F.parent
NSD = OC / "flowdcn" / "vendor" / "NeuralSolver" / "src" / "diffusion"
sys.path.insert(0, str(OC / "flowdcn" / "vendor" / "pylib"))
from lion_pytorch import Lion  # noqa: E402
SMIN, SMAX, RHO = ec.SIGMA_MIN, ec.SIGMA_MAX, 7
DEV = "cuda"
SHAPE = (3, 64, 64)
STATE = Path(__file__).resolve().parents[1] / "state" / ffq.DS


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_dss_official():
    for nm, rel_p in [("guidance", "base/guidance.py"), ("scheduling", "base/scheduling.py"), ("sampling", "base/sampling.py")]:
        load_mod(f"src.diffusion.base.{nm}", NSD / rel_p)
    return load_mod("src.diffusion.solver_training", NSD / "solver_training.py")


def get_den():
    net = ec.load_net(DEV)
    net.requires_grad_(False)

    def den(x, s, y):
        return net(x, s.expand(x.shape[0]), class_labels=None)

    return net, den


def sigma_of_u(u):
    a, b = SMIN ** (1 / RHO), SMAX ** (1 / RHO)
    return (a + u * (b - a)) ** RHO


class DSSSource(torch.nn.Module):
    """Official NeuralSolverSampler parameters and update on the EDM sigma axis (alpha=1, rho-7 time map), softmax timedeltas."""

    def __init__(self, n):
        super().__init__()
        self.num_steps = n
        self._raw_solver_coeffs = torch.nn.Parameter(torch.eye(n) * 0)
        self._raw_timedeltas = torch.nn.Parameter(torch.ones(n))
        self.guidance = 1.0

    def step_deltas(self):
        return torch.softmax(self._raw_timedeltas, dim=0)

    def _timesteps(self):
        return torch.cumsum(torch.softmax(self._raw_timedeltas, dim=0), dim=0)

    def forward(self, net, x, labels, return_x_trajectory=False):
        n = self.num_steps
        u = torch.ones((), device=x.device)
        preds, trajs = [], [x]
        dts = self.step_deltas()
        for i in range(n):
            u_next = (u - dts[i]).clamp(min=0)
            sig, sig_next = sigma_of_u(u), sigma_of_u(u_next)
            x0 = net(x, sig.expand(x.shape[0]), labels)
            preds.append(x0)
            mix, used = 0.0, 0.0
            for j in range(i):
                if n <= 6 and i >= n - 2 and j != i - 1:
                    continue
                mix = mix + self._raw_solver_coeffs[i, j] * preds[j]
                used = used + self._raw_solver_coeffs[i, j]
            mix = mix + (1 - used) * x0
            x = (sig_next / sig) * x + (1 - sig_next / sig) * mix
            u = u_next
            trajs.append(x)
        return trajs if return_x_trajectory else trajs[-1]


class CachedTeacher:
    def __init__(self):
        self.guidance, self.cache = 1.0, None

    def __call__(self, net, images, labels, return_x_trajectory=False):
        return self.cache


@torch.no_grad()
def dss_teacher(den, x, y, steps=100):
    sig = sigma_of_u(torch.linspace(1, 0, steps + 1, device=x.device, dtype=torch.float64)).float()
    trajs = [x]
    for k in range(steps):
        d = (x - den(x, sig[k], y)) / sig[k]
        x = x + (sig[k + 1] - sig[k]) * d
        trajs.append(x)
    return trajs


def dss_export(src):
    n = src.num_steps
    dt = src.step_deltas().detach().cpu().double().numpy()
    C = np.tril(src._raw_solver_coeffs.detach().cpu().double().numpy(), -1)
    if n <= 6:
        for i in (n - 2, n - 1):
            for j in range(i - 1):
                C[i, j] = 0.0
    return dt, C


@torch.no_grad()
def dss_converted(den, latents, dt, C):
    """Sampler driven only by the exported (dt, C); latents are unit normal."""
    n = len(dt)
    dts = torch.as_tensor(dt, device=latents.device, dtype=torch.float32)
    x = latents * SMAX
    u = torch.ones((), device=x.device)
    preds = []
    for i in range(n):
        u_next = (u - dts[i]).clamp(min=0)
        sig, sig_next = sigma_of_u(u), sigma_of_u(u_next)
        x0 = den(x, sig, None)
        preds.append(x0)
        mix, used = 0.0, 0.0
        for j in range(i):
            mix = mix + float(C[i, j]) * preds[j]
            used = used + float(C[i, j])
        mix = mix + (1 - used) * x0
        x = (sig_next / sig) * x + (1 - sig_next / sig) * mix
        u = u_next
    return x


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def gate_equiv(net, den, n, k=16):
    """Untrained DSS (uniform u, rho-7 map) vs diff-sampler euler polynomial rho 7, and exported-vs-official forward, on the same seeds."""
    src = DSSSource(n).to(DEV)
    noise = ffq.seed_noise64(list(range(k)))
    with torch.no_grad():
        off = src(lambda x, s, yy: den(x, s, yy), noise * SMAX, None)
        ref = ec.diff_sampler("euler", n)(net, noise)
    dt, C = dss_export(src)
    return rel(off, ref), rel(dss_converted(den, noise, dt, C), off)


def train(ns, iters, cap_s, bs, lr=1e-2):
    strain = load_dss_official()
    net, den = get_den()
    STATE.mkdir(parents=True, exist_ok=True)
    tag = "N" + "".join(str(n) for n in ns)
    state_path = STATE / f"state_{tag}.pt"
    teacher = CachedTeacher()
    srcs = {n: DSSSource(n).to(DEV) for n in ns}
    opts = {n: Lion(srcs[n].parameters(), lr=lr, weight_decay=0.0) for n in ns}
    trainers = {}
    for n in ns:
        t = strain.TrajsReWeightTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
        t.setup(teacher, srcs[n])
        trainers[n] = t
    it, spent = 0, 0.0
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        it, spent = st["iters"], st["gpu_s"]
        for n in ns:
            srcs[n].load_state_dict(st["src"][n])
            opts[n].load_state_dict(st["opt"][n])
    g = torch.Generator(device=DEV).manual_seed(1234 + it)
    t0 = time.time()
    fn = lambda xx, s, yy: den(xx, s, yy)  # noqa: E731

    def save():
        torch.save({"iters": it, "gpu_s": spent + time.time() - t0, "src": {n: srcs[n].state_dict() for n in ns}, "opt": {n: opts[n].state_dict() for n in ns}}, state_path)

    while it < iters and time.time() - t0 < cap_s:
        x = torch.randn(bs, *SHAPE, device=DEV, generator=g) * SMAX
        teacher.cache = dss_teacher(den, x, None)
        for n in ns:
            loss = trainers[n]([fn], x, None)["loss"]
            opts[n].zero_grad()
            loss.backward()
            opts[n].step()
        it += 1
        if it % 50 == 0 or it <= 3:
            print(f"dss {ffq.DS} {tag} it {it} loss {loss.item():.5f} elapsed {time.time() - t0:.0f}s s_per_iter {(time.time() - t0) / max(1, it):.3f}", flush=True)
        if it % 500 == 0:
            save()
    save()
    stop = "iters" if it >= iters else "time cap"
    for n in ns:
        dt, C = dss_export(srcs[n])
        noise = ffq.seed_noise64(list(range(16)))
        with torch.no_grad():
            err = rel(dss_converted(den, noise, dt, C), srcs[n](lambda x, s, yy: den(x, s, yy), noise * SMAX, None))
        print(f"dss N{n}: iters {it} stop {stop} converted-vs-official rel L2 {err:.3e}", flush=True)
        (STATE / f"dss_N{n}.json").write_text(json.dumps({"dt": dt.tolist(), "C": C.tolist(), "iters": it, "stop": stop, "gpu_s": spent + time.time() - t0, "verify_rel_l2": err}))


def evaluate(ns, n_img):
    net, den = get_den()
    for n in ns:
        c = json.load(open(STATE / f"dss_N{n}.json"))
        dt, C = np.array(c["dt"]), np.array(c["C"])
        t0 = time.time()
        imgs = ec.gen(lambda nn, x: dss_converted(den, x, dt, C), net, list(range(n_img)), 250)
        fid = ec.fid(imgs)
        rec = dict(dataset=ffq.DS, method="DSS", nfe=n, fid=fid, n=n_img, seeds=f"0-{n_img - 1}", schedule="learned softmax timedeltas+coeffs", afs=False, source="ours", code="NeuralSolver (DSS) official, ported edm2_img512/scripts/learned_edm2.py",
                   notes=f"grid P: official recipe (Lion lr 1e-2, bs 16, TrajsReWeightTrainer, online DDIM-100 teacher, softmax dt), last iterate after {c['iters']} iters (stop {c['stop']}), 1 seed, gpu_s {c['gpu_s']:.0f}, verify_rel_l2 {c['verify_rel_l2']:.1e}")
        ec.log_result(str(F / "results.jsonl"), **rec)
        print(f"DSS {ffq.DS} N{n} fid={fid:.3f} {time.time() - t0:.0f}s", flush=True)


def gate():
    net, den = get_den()
    for n in (3, 4, 5, 6):
        e_ref, e_conv = gate_equiv(net, den, n)
        print(f"GATE {ffq.DS} N{n} untrained-DSS vs diff-sampler euler poly7 rel L2 {e_ref:.3e}; exported-vs-official {e_conv:.3e}", flush=True)
    strain = load_dss_official()
    bs = 16
    for ns in ([3, 4], [5, 6]):
        teacher = CachedTeacher()
        srcs = {n: DSSSource(n).to(DEV) for n in ns}
        opts = {n: Lion(srcs[n].parameters(), lr=1e-2, weight_decay=0.0) for n in ns}
        trainers = {}
        for n in ns:
            t = strain.TrajsReWeightTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
            t.setup(teacher, srcs[n])
            trainers[n] = t
        torch.cuda.reset_peak_memory_stats()
        for it in range(6):
            if it == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            x = torch.randn(bs, *SHAPE, device=DEV) * SMAX
            teacher.cache = dss_teacher(den, x, None)
            for n in ns:
                loss = trainers[n]([lambda xx, s, yy: den(xx, s, yy)], x, None)["loss"]
                opts[n].zero_grad()
                loss.backward()
                opts[n].step()
        torch.cuda.synchronize()
        print(f"GATE {ffq.DS} train N{ns} s_per_iter {(time.time() - t0) / 4:.3f} peak_mem_GB {torch.cuda.max_memory_allocated() / 1e9:.1f} loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gate", "train", "eval"])
    p.add_argument("--ns", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--iters", type=int, default=12500)
    p.add_argument("--cap-s", type=float, default=1e9)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--n-img", type=int, default=50000)
    a = p.parse_args()
    {"gate": gate, "train": lambda: train(a.ns, a.iters, a.cap_s, a.bs), "eval": lambda: evaluate(a.ns, a.n_img)}[a.cmd]()
