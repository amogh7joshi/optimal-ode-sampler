"""Collect the CFG ablation A-C (submit.py) into collected.json and tables.md: mean and std over seeds (std with ddof 1, n shown).

python results/experiments/cfg_ablation/collect.py

A  per (CFG, NFE), free endpoint: MSE vs MMD objective: FID-50k, FD-DINOv2, held-out MMD and paired MSE (test[:1000]).
B  per (CFG, NFE, objective): fixed vs free endpoint: terminal sensitivity of the training objective at the fixed optimum
   (dJ/dt_N and per unit RMS change of the samples), learned t_N, and free - fixed changes of MSE, MMD, FID, FD-DINOv2,
   output variance (latent, pixels; ratio to the teacher) and high-frequency energy (hf ratio to the teacher).
C  transfer matrix per (NFE, objective, endpoint): training CFG x evaluation CFG, FID-50k and FD-DINOv2, and the degradation
   score(train g, eval g') - score(train g', eval g') against the sampler optimised at the target CFG.
Also: gradient-cancellation ratio (MSE, MMD) and excluded-direction sensitivities (S2 -> S3 row sums) per cell, learned t grids.
Missing files are reported as missing; partial results are tabulated with their n.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from submit import CFGS, ENDPOINTS, NFES, OBJECTIVES, REUSE, ROOT, SEEDS, name_of  # noqa: E402


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def control_path(g, n, obj, ep, s) -> Path:
    own = HERE / "controls" / f"{name_of(g, n, obj, ep, s)}.json"
    if g == "1.375" and obj == "mmd" and ep == "free" and not own.exists():
        return ROOT / REUSE.format(n=n, s=s)
    return own


def gather() -> dict:
    out = {}
    for g in CFGS:
        for n in NFES:
            for obj in OBJECTIVES:
                for ep in ENDPOINTS:
                    for s in SEEDS:
                        name = name_of(g, n, obj, ep, s)
                        ctl, an = load(control_path(g, n, obj, ep, s)), load(HERE / "analysis" / f"{name}.json")
                        r = dict(cfg=g, nfe=n, objective=obj, endpoint=ep, seed=s, control=str(control_path(g, n, obj, ep, s).relative_to(ROOT)),
                                 trained=ctl is not None, scores={})
                        for ge in CFGS:
                            sc = load(HERE / "scores" / f"{name}_at{ge}.json")
                            if sc:
                                r["scores"][ge] = dict(fid=sc["fid"], fd_dinov2=sc.get("fd_dinov2"))
                        if ctl is not None:
                            r["steps"] = ctl.get("steps", ctl.get("iters"))
                        if an:
                            r["heldout"] = an["heldout"]
                            r["t_N"], r["sigma_N"] = an["control_forms"]["t_N"], an["control_forms"]["sigma_N"]
                            r["t"], r["W"] = an["control_forms"]["velocity_form"]["t"], an["control_forms"]["velocity_form"]["W"]
                            r["cancellation"] = {k: an["cancellation"][k]["all"]["ratio"] for k in ("mse", "mmd")}
                            r["var_fraction"] = {k: an["cancellation"][k]["all"]["var_fraction"] for k in ("mse", "mmd")}
                            if "excluded" in an:
                                r["excluded"] = dict(aggregate=an["excluded"]["aggregate"], directions=[
                                    dict(direction=d["direction"], mse=d["mse"]["per_rms"], mmd=d["mmd"]["per_rms"]) for d in an["excluded"]["directions"]])
                            if "terminal" in an:
                                r["terminal"] = {k: an["terminal"][k] for k in ("mse", "mmd")}
                            r["output"] = dict(latent_var_ratio=an["output_stats"]["ratio"]["across_batch_var"])
                            if "image_stats" in an:
                                ir = an["image_stats"]["ratio"]
                                r["output"].update(pixel_var_ratio=ir["pixel_across_batch_var"], image_hf_ratio=ir["image_hf"], latent_hf_ratio=ir["latent_hf"])
                        out[name] = r
    return out


def stat(vals: list) -> tuple:
    v = [x for x in vals if x is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)


def fmt(vals: list, p: int = 3, sci: bool = False) -> str:
    m, s, k = stat(vals)
    if m is None:
        return "missing"
    f = (lambda x: f"{x:.{p}e}") if sci else (lambda x: f"{x:.{p}f}")
    return f"{f(m)} ± {f(s)} ({k})"


def seeds(R, g, n, obj, ep, get) -> list:
    out = []
    for s in SEEDS:
        r = R[name_of(g, n, obj, ep, s)]
        try:
            out.append(get(r))
        except (KeyError, TypeError):
            out.append(None)
    return out


def tables(R: dict) -> str:
    L = ["# CFG ablation A-C (SiT-XL/2, S2_full_history), mean ± std over seeds (n)", ""]
    sc = lambda ge, k: (lambda r: r["scores"][ge][k])  # noqa: E731
    L += ["## A. Objective (free endpoint), scored at the training CFG", "",
          "| CFG | N | objective | FID-50k | FD-DINOv2 | held-out MMD | held-out MSE |", "|---|---|---|---|---|---|---|"]
    for g in CFGS:
        for n in NFES:
            for obj in OBJECTIVES:
                L.append(f"| {g} | {n} | {obj} | {fmt(seeds(R, g, n, obj, 'free', sc(g, 'fid')))} | {fmt(seeds(R, g, n, obj, 'free', sc(g, 'fd_dinov2')), 2)} | "
                         f"{fmt(seeds(R, g, n, obj, 'free', lambda r: r['heldout']['mmd']), 3, True)} | {fmt(seeds(R, g, n, obj, 'free', lambda r: r['heldout']['mse']), 3, True)} |")
    L += ["", "## B. Terminal relaxation: fixed (sigma_N = 1e-5) vs free endpoint; delta = free - fixed (per seed, then mean)", "",
          "| CFG | N | objective | dJ/dt_N at fixed (own objective) | per unit RMS | learned t_N (free) | dMSE | dMMD | dFID | dFD-DINOv2 | d latent var ratio | d pixel var ratio | d image HF ratio |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in CFGS:
        for n in NFES:
            for obj in OBJECTIVES:
                d = lambda get: [None if a is None or b is None else a - b for a, b in zip(seeds(R, g, n, obj, "free", get), seeds(R, g, n, obj, "fixed", get))]  # noqa: E731
                L.append(f"| {g} | {n} | {obj} | {fmt(seeds(R, g, n, obj, 'fixed', lambda r: r['terminal'][obj]['dJ_dt_N']), 3, True)} | "
                         f"{fmt(seeds(R, g, n, obj, 'fixed', lambda r: r['terminal'][obj]['per_rms']), 3, True)} | {fmt(seeds(R, g, n, obj, 'free', lambda r: r['t_N']), 5)} | "
                         f"{fmt(d(lambda r: r['heldout']['mse']), 3, True)} | {fmt(d(lambda r: r['heldout']['mmd']), 3, True)} | {fmt(d(sc(g, 'fid')))} | {fmt(d(sc(g, 'fd_dinov2')), 2)} | "
                         f"{fmt(d(lambda r: r['output']['latent_var_ratio']))} | {fmt(d(lambda r: r['output']['pixel_var_ratio']))} | {fmt(d(lambda r: r['output']['image_hf_ratio']))} |")
    for metric, p in (("fid", 3), ("fd_dinov2", 2)):
        L += ["", f"## C. Transfer matrix, {metric} (rows: training CFG, columns: evaluation CFG); degradation = entry - (trained at the evaluation CFG)", ""]
        for n in NFES:
            for obj in OBJECTIVES:
                for ep in ENDPOINTS:
                    L += [f"### N{n} {obj} {ep}", "", "| train \\ eval | " + " | ".join(CFGS) + " |", "|---|" + "---|" * len(CFGS)]
                    for g in CFGS:
                        cells = []
                        for ge in CFGS:
                            v, own = seeds(R, g, n, obj, ep, sc(ge, metric)), seeds(R, ge, n, obj, ep, sc(ge, metric))
                            m, mo = stat(v)[0], stat(own)[0]
                            cells.append("missing" if m is None else f"{m:.{p}f}" + ("" if g == ge or mo is None else f" ({m - mo:+.{p}f})"))
                        L.append(f"| {g} | " + " | ".join(cells) + " |")
                    L.append("")
    L += ["## Gradient cancellation ||mean g|| / mean ||g|| (own coordinates, test[:1000]) and excluded row-sum sensitivities (S2 -> S3, l2 over rows, per unit RMS)", "",
          "| CFG | N | objective | endpoint | ratio MSE | ratio MMD | excluded MSE | excluded MMD |", "|---|---|---|---|---|---|---|---|"]
    for g in CFGS:
        for n in NFES:
            for obj in OBJECTIVES:
                for ep in ENDPOINTS:
                    L.append(f"| {g} | {n} | {obj} | {ep} | {fmt(seeds(R, g, n, obj, ep, lambda r: r['cancellation']['mse']))} | {fmt(seeds(R, g, n, obj, ep, lambda r: r['cancellation']['mmd']))} | "
                             f"{fmt(seeds(R, g, n, obj, ep, lambda r: r['excluded']['aggregate']['mse']['l2_per_rms']), 3, True)} | "
                             f"{fmt(seeds(R, g, n, obj, ep, lambda r: r['excluded']['aggregate']['mmd']['l2_per_rms']), 3, True)} |")
    L += ["", "## Learned evaluation grids t_0..t_N (mean over seeds)", "", "| CFG | N | objective | endpoint | t |", "|---|---|---|---|---|"]
    for g in CFGS:
        for n in NFES:
            for obj in OBJECTIVES:
                for ep in ENDPOINTS:
                    ts = [t for t in seeds(R, g, n, obj, ep, lambda r: r["t"]) if t is not None]
                    L.append(f"| {g} | {n} | {obj} | {ep} | " + ("missing" if not ts else ", ".join(f"{v:.4f}" for v in np.mean(ts, 0)) + f" ({len(ts)})") + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    R = gather()
    (HERE / "collected.json").write_text(json.dumps(R, indent=1))
    (HERE / "tables.md").write_text(tables(R))
    done = sum(r["trained"] for r in R.values()), sum(len(r["scores"]) for r in R.values()), sum("heldout" in r for r in R.values())
    print(f"{len(R)} cells: {done[0]} controls, {done[1]} score files, {done[2]} analyses -> {HERE / 'tables.md'}")
