"""I1 of Directive I: first-order price of moving S2's first network call, at trained recipe_v2 S2 samplers (no training). Rules: rules.md.
Coordinates at S2: r (t(tau) = t_0 + r (t_1 - t_0), one-sided r >= 0), c, dr_1..dr_N (row sums). fp32 nets without TF32, fp64 coefficients and sums.
python price.py --model sit --nfe 4   -> prices/<model>_<nfe>.json"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
import tableau  # noqa: E402
from provenance import stamp  # noqa: E402
from query_placement import flow_time  # noqa: E402

M = Path(os.environ.get("OC_EXPERIMENTS", "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"))  # another cluster: its results folder
BATCHES, BATCH, N_FD, TRUST = 10, 32, 64, 0.01
STEP = dict(r=0.05, other=0.02)  # finite-difference steps: large against the fp32 rounding of a sample (~5e-4 relative)


def sampler(bb, a, B, theta):
    """S2 at theta = 0 (r, c - 1, dr_1..dr_N)."""
    n = B.shape[1]
    t0, t1 = flow_time(a[0]), flow_time(a[1])
    t = t0 + theta[0] * (t1 - t0)
    sub = torch.zeros_like(B)
    sub[range(1, n + 1), range(n)] = 1
    W = B + sub * torch.cat([theta.new_zeros(1), theta[2:]])[:, None]
    query = ((1 + theta[1]) * (1 - t0) / t, (1 - t) / t)

    def generate(z, y, grad=False):
        f = lambda v: v.to(z.dtype)  # noqa: E731
        return bb.sample_from(tableau.rollout(lambda u, s: bb.denoise(u, s, y), z, f(a), f(W), grad, query=tuple(map(f, query))), f(a[-1]))
    return generate


def one_sided_price(g, G, delta):
    """Largest first-order decrease over steps with e' G e <= delta^2 and e_0 >= 0 (e_0 = r when present)."""
    def best(idx):
        gi, Gi = g[idx], G[idx][:, idx]
        d = -torch.linalg.pinv(Gi, rtol=1e-10, hermitian=True) @ gi
        return float(delta * (-(gi @ d)).clamp_min(0).sqrt()), d
    every = list(range(len(g)))
    p, d = best(every)
    if float(d[0]) >= 0:
        return p
    return best(every[1:])[0] if len(every) > 1 else 0.0


def main(model: str, nfe: int, chunk: int = 32) -> None:
    bb = backbones.load(model, fast=False)
    endpoint.strict(bb)
    dev, data, cost = bb.device, bb.split("test"), bb.cost()
    bank = torch.load(bb.data / "bank.pt").to(dev).double()
    z, y = data["noise"], data["label"]
    delta, rows = TRUST * float(data["ref"].double().square().mean().sqrt()), []
    for seed in (123, 124, 125):
        saved = json.loads((M / f"recipe_v2/controls/{model}_{nfe}steps_mmd_s2_freeendpoint_seed{seed}.json").read_text())
        a, B = (torch.tensor(saved["denoiser_form"][k], dtype=torch.float64, device=dev) for k in ("a", "B"))
        grads, J = [], []
        for b in range(BATCHES):
            i = slice(b * BATCH, (b + 1) * BATCH)
            theta = torch.zeros(nfe + 2, dtype=torch.float64, device=dev, requires_grad=True)
            parts = list(zip(z[i].split(chunk), y[i].split(chunk)))
            with torch.no_grad():
                f = torch.cat([cost.features(bb, sampler(bb, a, B, theta)(u, v)) for u, v in parts]).double()
            loss = cost.mmd(f.requires_grad_(), bank)
            total = torch.zeros_like(theta)  # exact gradient of the batch, chunk samples at a time (as shooting.batch_backward)
            for (u, v), w in zip(parts, torch.autograd.grad(loss, f)[0].split(chunk)):
                total += torch.autograd.grad((cost.features(bb, sampler(bb, a, B, theta)(u, v, True), grad=True).double() * w).sum(), theta)[0]
            grads.append(total)
            J.append(float(loss.detach()))
        gb = torch.stack(grads)
        g, se = gb.mean(0), gb.std(0) / BATCHES ** 0.5
        with torch.no_grad():
            at = lambda k, h: torch.cat([sampler(bb, a, B, torch.zeros(nfe + 2, dtype=torch.float64, device=dev).index_fill(0, torch.tensor([k], device=dev), h))(z[j:j + BATCH], y[j:j + BATCH]).double()  # noqa: E731
                                         for j in range(0, N_FD, BATCH)]).flatten()
            h = STEP["r"]
            cols = [(-3 * at(0, 0.0) + 4 * at(0, h) - at(0, 2 * h)) / (2 * h)]
            h = STEP["other"]
            cols += [(at(k, h) - at(k, -h)) / (2 * h) for k in range(1, nfe + 2)]
            X = torch.stack(cols, 1)
        G = X.T @ X / len(X)
        rms = G.diagonal().sqrt()
        t0, t1 = flow_time(a[0]), flow_time(a[1])
        two = lambda idx: one_sided_price(g[idx], G[idx][:, idx], delta)  # noqa: E731
        free = list(range(2, nfe + 2))
        p_rows = float(delta * (g[free] @ torch.linalg.pinv(G[free][:, free], rtol=1e-10, hermitian=True) @ g[free]).clamp_min(0).sqrt())
        rows.append(dict(model=model, nfe=nfe, seed=seed, level_start=float(a[0]), level_next=float(a[1]), J=sum(J) / BATCHES, trust_delta=delta,
                         dJ_dr=float(g[0]), dJ_dr_se=float(se[0]), dJ_dtau=float(-g[0] / (t1 - t0) / (1 + a[0]) ** 2), dJ_dc=float(g[1]), dJ_dc_se=float(se[1]),
                         z_r=float(g[0] / se[0]), z_c=float(g[1] / se[1]), rms_r=float(rms[0]), rms_c=float(rms[1]),
                         price_tau=two([0]), price_c=float(delta * g[1].abs() / rms[1]), price_query=two([0, 1]), price_rows=p_rows,
                         floor_tau=float(delta * se[0] / rms[0]), floor_c=float(delta * se[1] / rms[1]), floor_rows=float(delta * (se[free] / rms[free]).norm()),
                         gradient=g.tolist(), gradient_se=se.tolist(), J_batches=J))
        print(json.dumps({k: v for k, v in rows[-1].items() if not isinstance(v, list)}), flush=True)
    (M / f"query_placement/prices/{model}_{nfe}.json").write_text(json.dumps(stamp(dict(rows=rows, plain_name="price of query placement at S2", registry_row="none")), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=32, help="samples differentiated at once (16 on a 48 GB card)")
    main(**vars(ap.parse_args()))
