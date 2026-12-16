"""Reference-free denoising-residual statistic K of several samplers (docs/cribs/DIRECTIVE_REFFREE_COST.md; math in src/residual_stat.py).

python scripts/residual_stat.py --model edm2 --n 2048 --draws 4 --out results/experiments/refree_cost/edm2
python scripts/residual_stat.py --model toy_moons_diffusion --n 64 --draws 2 --out /tmp/rs_toy   (CPU check; no FIDs)

Generates each sampler's n final latents once (memory only; the output of scripts/evaluate.py's sampler(), for SiT after
sample_from's division by 1 + a_N; the reference = src/endpoint.py's truncated solver, raw state at the conventional endpoint
backbone.a_end) from one noise table and one label table shared by every sampler. Then for each sampler, sigma and draw:
x_s = x + sigma * eps (fresh eps per sample, per draw), D = backbone.denoise(x_s, sigma, y), features of decode(D)
(objective.Features: DINOv2-B/14 [CLS; mean patch] of backbone.images(D)), K for the three kernels. Writes DIR/rows.csv and
DIR/meta.json after every (sampler, sigma).
K = the mean over draws (= the U-statistic of the draw-averaged pair terms M), std = across draws (ddof 1), ci = bootstrap 95%
percentile interval over samples on the draw-averaged M, K_norm = the mean over draws of the per-draw K_norm.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "scripts"))  # for evaluate.py; src stays first (residual_stat = src/residual_stat.py)
import backbones
from provenance import stamp
import baselines
import control_spaces
import endpoint
import objective
import residual_stat as rs
import velocity_form
from evaluate import sampler as evaluate_sampler  # scripts/evaluate.py

NOISE_SEED, LABEL_SEED, EPS_SEED, BOOT_SEED = 20261215, 20261216, 20261217, 20261218
CLASSES, RESAMPLES, SIGMAS = 1000, 1000, (0.1, 0.2, 0.5, 1.0, 2.0)
ENDPOINT = ROOT / "results" / "experiments" / "endpoint"
BENCH = ROOT / "docs" / "tracker" / "main_benchmark.csv"
COLUMNS = ("model", "sampler", "nfe", "endpoint", "sigma", "kernel", "K", "K_norm", "std", "ci_lo", "ci_hi", "fid", "fid_kind")

# name -> (kind, solver or control name, main_benchmark method_key); every model's set is the directive's seven samplers.
SAMPLERS = dict(
    edm2=dict(euler=("solver", "euler", "euler"), dpmpp3m=("solver", "dpmpp3m", "dpmpp3m"), ipndm=("solver", "ipndm", "ipndm"),
              ours_free_n4=("control", "edm2_N4_s123_A1", None), ours_fixed_n4=("control", "edm2_N4_s123_A2", None),
              ours_free_n6=("control", "edm2_N6_s123_A1", None), reference=("reference", None, None)),
    sit=dict(euler=("solver", "ab1", "euler"), dpmpp2m=("solver", "dpmpp2m", "dpmpp2m"), ab3=("solver", "ab3", "ab3"),
             ours_free_n4=("control", "sit_N4_s123_A1", None), ours_fixed_n4=("control", "sit_N4_s123_A2", None),
             ours_free_n6=("control", "sit_N6_s123_A1", None), reference=("reference", None, None)),
)
TOY_SAMPLERS = dict(euler=("solver", "euler", None), ipndm=("solver", "ipndm", None), dpmpp3m=("solver", "dpmpp3m", None),
                    reference=("reference", None, None))  # CPU validation only: no controls, no FIDs


def samplers_of(model: str) -> dict:
    if model in SAMPLERS:
        return SAMPLERS[model]
    assert model.startswith("toy_"), f"no sampler set for {model}"
    return TOY_SAMPLERS


def shared_inputs(backbone, n: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unit noise [n, ...] from one CPU generator (NOISE_SEED) and labels = a fixed permutation (LABEL_SEED) of i % 1000."""
    z0, y0 = backbone.eval_inputs(torch.arange(1))  # only for the sample shape and whether the model is class-conditional
    z = torch.randn((n, *z0.shape[1:]), generator=torch.Generator().manual_seed(NOISE_SEED))
    y = None if y0 is None else (torch.arange(n) % CLASSES)[torch.randperm(n, generator=torch.Generator().manual_seed(LABEL_SEED))]
    return z, y


def describe(backbone, model: str, spec: tuple) -> dict:
    """nfe and endpoint sigma_N of a sampler, and its source."""
    kind, what, _ = spec
    if kind == "solver":
        a, B = baselines.baseline(what, 4, backbone)
        return dict(kind=kind, solver=what, nfe=B.shape[1], endpoint=float(a[-1]), source=f"baselines.baseline('{what}', 4)")
    if kind == "control":
        path = ENDPOINT / "controls" / f"{what}.json"
        vf = control_spaces.load(path)[0]
        return dict(kind=kind, control=str(path.relative_to(ROOT)), nfe=vf.n, endpoint=float(velocity_form.level(vf.t[-1])),
                    source="scripts/evaluate.py sampler() (velocity_form.generate)")
    return dict(kind=kind, nfe=None, endpoint=float(backbone.a_end), source="endpoint.truncated, raw state at backbone.a_end",
                reference=endpoint.reference_solver(backbone))


@torch.no_grad()
def generate(backbone, spec: tuple, info: dict, z: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
    """Final latents of one sampler, in sample_batch chunks, on the backbone's device."""
    kind, what, _ = spec
    if kind != "reference":
        fn = evaluate_sampler(backbone, str(ROOT / info["control"]) if kind == "control" else None, what if kind == "solver" else None, 4)[0]
    out = []
    for i in range(0, len(z), backbone.sample_batch):
        zb = z[i:i + backbone.sample_batch].to(backbone.device)
        yb = None if y is None else y[i:i + backbone.sample_batch].to(backbone.device)
        if kind == "reference":
            x, _, nfe = endpoint.truncated(backbone, zb, yb, [backbone.a_end])[backbone.a_end]
            info["nfe"] = nfe
        else:
            x = fn(zb, yb)
        out.append(x.float())
    return torch.cat(out)


def feature_fn(backbone):
    """Image backbones: objective.Features (training DINOv2-B/14) of backbone.images(D). Toys: the points themselves."""
    if isinstance(backbone, backbones.ImageBackbone):
        net = objective.Features(backbone.device)
        return lambda d: net(backbone.images(d))
    return lambda d: d.flatten(1).float()


@torch.no_grad()
def noised(backbone, features, x: torch.Tensor, y: torch.Tensor | None, sigma: float, seed: int):
    """x_s = x + sigma * eps (eps: CPU generator seed), D = backbone.denoise(x_s, sigma, y), features of decode(D)."""
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)).to(x.device)
    xs = x + sigma * eps
    level = torch.tensor(sigma, dtype=torch.float32, device=x.device)
    d, f = [], []
    for i in range(0, len(x), backbone.sample_batch):
        db = backbone.denoise(xs[i:i + backbone.sample_batch], level, None if y is None else y[i:i + backbone.sample_batch]).float()
        d.append(db)
        f.append(features(db).float())
    return xs, torch.cat(d), torch.cat(f)


def eps_seed(draw: int, sigma: float) -> int:
    return EPS_SEED + 100000 * draw + round(sigma * 1000)


def fid_of(model: str, spec: tuple) -> tuple[float, str]:
    """FID of the sampler and its kind: fid50k from the tracker / endpoint scores, the reference's FID-10k if 50k is missing."""
    kind, what, key = spec
    if kind == "solver" and key:
        with open(BENCH) as fh:
            vals = {float(r["value"]) for r in csv.DictReader(fh) if r["model_key"] == model and r["method_key"] == key
                    and r["nfe"] == "4" and r["metric"] == "fid50k" and r["status"] == "done"}
        assert len(vals) == 1, f"{model} {key}: {vals}"
        return vals.pop(), "fid50k (docs/tracker/main_benchmark.csv)"
    if kind == "control":
        return json.loads((ENDPOINT / "scores" / f"{what}_50k.json").read_text())["fid"], "fid50k (endpoint/scores)"
    if kind == "reference" and model in SAMPLERS:
        conv = backbones.BACKBONES[model].a_end
        for folder, label in ((f"{model}_50k", "fid50k"), (f"{model}_val10k", "fid10k (val noise)")):
            path = ENDPOINT / "expB" / folder / "results.json"
            if path.exists():
                return json.loads(path.read_text())["rows"][f"raw_sigma{conv:g}"]["fid"], f"{label} (endpoint/expB/{folder}, raw_sigma{conv:g})"
    return math.nan, ""


def tf32_state() -> dict:
    return dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32)


def write(out: Path, rows: list[dict], meta: dict) -> None:
    with open(out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps(stamp(meta), indent=1))


def main(model: str, n: int, draws: int, sigmas: list[float], out: str, resamples: int = RESAMPLES, only: list[str] | None = None) -> None:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bb = backbones.load(model)  # sets matmul TF32 per backbone (on for image backbones); cudnn TF32 at the torch default
    specs = {k: v for k, v in samplers_of(model).items() if not only or k in only}
    features = feature_fn(bb)
    z, y = shared_inputs(bb, n)
    yd = None if y is None else y.to(bb.device)
    fp16 = sorted({str(m.use_fp16) for v in vars(bb).values() if isinstance(v, torch.nn.Module) for m in v.modules() if hasattr(m, "use_fp16")})
    meta = dict(
        model=model, n=n, draws=draws, sigmas=sigmas, resamples=resamples, tf32_at_start=tf32_state(), use_fp16_flags=fp16,
        device=torch.cuda.get_device_name() if bb.device == "cuda" else "cpu", torch=torch.__version__,
        seeds=dict(noise=f"torch.randn((n, *shape), generator=torch.Generator().manual_seed({NOISE_SEED})) on CPU, shared by every sampler",
                   labels=None if y is None else f"(arange(n) % {CLASSES})[torch.randperm(n, generator=manual_seed({LABEL_SEED}))]",
                   eps=f"draw d, level sigma: torch.randn(x.shape, generator=manual_seed({EPS_SEED} + 100000 d + round(1000 sigma))) on CPU; "
                       "the same eps for every sampler (common random numbers), fresh per sample, per draw and per sigma",
                   bootstrap=f"bootstrap_counts(n, {resamples}, seed {BOOT_SEED}): one table of index resamples for every (sampler, sigma, kernel)"),
        conversion=("VE frame of backbones.py: x_s = x + sigma * eps, D = backbone.denoise(x_s, sigma, y). SiT (LatentFlow.denoise): "
                    "t = 1 / (1 + sigma), x_t = t * x_s = t x + (1 - t) eps (the flow interpolant), D = x_t + (1 - t) v(x_t, t) with CFG "
                    "1.375 on all channels. EDM2: guide(u, sigma).lerp(net(u, sigma), 1.4) (autoguidance, guid-fid preset)."),
        statistic=("r_i = x_i - D_i flattened (float64); K = sum_{i != j} <r_i, r_j> k_ij / (n (n - 1)); K_norm = K / (mean ||r_i||^2 * "
                   "mean_{i != j} k_ij), per draw then averaged; latent_gauss / dino_gauss: exp(-d^2 / (2 h^2)), h = lower median of the "
                   "i < j Euclidean distances (of flattened x_s / of the features), per draw; dino_cubic: (f.f' / 1536 + 1)^3"),
        aggregation=("K = mean over draws (= U-statistic of the draw-averaged M_ij = <r_i, r_j> k_ij); std = std over draws (ddof 1; NaN "
                     "for 1 draw); ci = 2.5/97.5 percentiles of the bootstrap replicates on the draw-averaged M: resample indices with "
                     "replacement (multiplicities c), K* = sum_{i != j} c_i c_j M_ij / (n^2 - sum c_i^2), i.e. pairs of distinct ORIGINAL indices"),
        features="objective.Features (DINOv2-B/14 [CLS; mean patch], each half L2-normalised, bicubic 224) of backbone.images(D) in sample_batch chunks"
                 if isinstance(bb, backbones.ImageBackbone) else "toy: the 2-D points (validation only)",
        samplers={}, records={}, timings=dict(load=round(time.time() - start, 1)))
    rows, counts = [], rs.bootstrap_counts(n, resamples, BOOT_SEED, bb.device)
    sets = {}
    for name, spec in specs.items():
        t0 = time.time()
        info = describe(bb, model, spec)
        sets[name] = generate(bb, spec, info, z, y)
        info["fid"], info["fid_kind"] = fid_of(model, spec)
        info["generate_seconds"] = round(time.time() - t0, 1)
        meta["samplers"][name] = info
        print(f"generated {name}: nfe {info['nfe']} endpoint {info['endpoint']:.6g} fid {info['fid']} {info['generate_seconds']}s", flush=True)
    for name, x in sets.items():
        info = meta["samplers"][name]
        for sigma in sigmas:
            t0 = time.time()
            acc, per = {}, {k: [] for k in rs.KERNELS}
            for draw in range(draws):
                xs, d, f = noised(bb, features, x, yd, sigma, eps_seed(draw, sigma))
                for k, v in rs.draw_terms(x, d, xs, f).items():
                    acc[k] = v.pop("M") / draws + acc.get(k, 0)
                    per[k].append(v)
                del xs, d, f
            for k in rs.KERNELS:
                K_draws = np.array([p["K"] for p in per[k]])
                K = float(K_draws.mean())
                check = float(rs.u_statistic(acc[k]))
                assert abs(check - K) <= 1e-9 * float(rs.u_statistic(acc[k].abs())) + 1e-300, (check, K)  # fp64 rounding of the pair sum
                reps = rs.bootstrap(acc[k], counts)
                lo, hi = rs.percentile_ci(reps)
                rows.append(dict(model=model, sampler=name, nfe=info["nfe"], endpoint=info["endpoint"], sigma=sigma, kernel=k, K=K,
                                 K_norm=float(np.mean([p["K_norm"] for p in per[k]])), std=float(K_draws.std(ddof=1)) if draws > 1 else math.nan,
                                 ci_lo=lo, ci_hi=hi, fid=info["fid"], fid_kind=info["fid_kind"]))
                meta["records"][f"{name}|{sigma:g}|{k}"] = dict(per_draw=per[k], bootstrap_std=float(reps.std()), u_stat_of_mean_M=check)
            del acc
            meta["timings"][f"{name}|{sigma:g}"] = round(time.time() - t0, 1)
            meta["tf32_at_end"], meta["timings"]["total"] = tf32_state(), round(time.time() - start, 1)
            write(out, rows, meta)
            print(f"{name} sigma {sigma:g}: " + " ".join(f"{r['kernel']} {r['K']:.4g}" for r in rows[-len(rs.KERNELS):]) + f" {time.time() - t0:.0f}s", flush=True)
    print(f"done {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--sigmas", default=",".join(f"{s:g}" for s in SIGMAS), help="comma-separated noise levels sigma (SiT: t = 1 / (1 + sigma))")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--samplers", help="comma-separated subset of the model's samplers (default: all)")
    ap.add_argument("--out", required=True, help="output folder (rows.csv, meta.json)")
    a = ap.parse_args()
    main(a.model, a.n, a.draws, [float(s) for s in a.sigmas.split(",")], a.out, a.resamples, a.samplers.split(",") if a.samplers else None)
