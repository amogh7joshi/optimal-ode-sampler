"""Stage 1 of Directive O: gradient of the terminal cost with respect to structured operator weights at trained scalar solvers. No training.

x_{k+1} = a_k x_0 + sum_j B_kj v_j. lam_{k+1} = dJ/dx_{k+1} (total adjoint, from one backward through zero taps on every state); the gradient of
the operator B_kj is G = E[lam_{k+1} v_j^T], of its weight on P_m E[lam_{k+1} . P_m v_j], of the scalar b_kj E[lam_{k+1} . v_j].
BATCHES disjoint batches of BATCH noises the solver never trained on (held_out); each batch is an independent estimate: for the MMD the
feature adjoint is computed within the batch, against the teacher bank. Networks in fp32 without TF32 (endpoint.strict), sums in fp64.

Saved per solver and cost (npz; pairs p = (k, source), source 0 = x_0, source j + 1 = v_j; n = BATCHES x BATCH in batch order):
  cells   [n, p, C, 8]     lam . P_cell s for every (latent channel, fine radial band) cell; every basis of structured_weights sums cells
  random  [n, p, 5, 8C]    the same for 5 Haar-random orthogonal splits with the cells' ranks (the bases' random controls sum them alike)
  gram    [p, B, B], gram_diag [p, B]   sums over sample pairs of (lam_k . lam_l)(s_k . s_l) per batch pair, and the k = l terms
  own     [n, P]           gradient in the solver's own free coordinates (C1), J [B] the cost of each batch
and per solver: power [n, source, C, 8], power_random [n, source, 5, 8C] = |P s|^2.

python diagnose.py --model sit --costs mmd,mse --controls A.json B.json --seeds 123 124 --out-names a b
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import backbones  # noqa: E402
import endpoint  # noqa: E402
import structured_weights as sw  # noqa: E402
from provenance import stamp  # noqa: E402
from velocity_form import level  # noqa: E402

OUT = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/structured_operators/diagnostics")
BATCHES, BATCH, DRAWS, SEEDS = 10, 256, 5, (123, 124, 125)


def held_out(backbone, seed: int) -> dict:
    """test + the calib sets of the other seeds: 3000 noises with teacher samples, unseen by the solver of this seed."""
    parts = [backbone.split(s) for s in ["test"] + [f"calib_s{o}" for o in SEEDS if o != seed]]
    return {k: torch.cat([p[k] for p in parts])[:BATCHES * BATCH] for k in ("noise", "label", "ref")}


class Cells:
    """Per-sample lam . P s of the fine cells and of the random splits of the same ranks."""

    def __init__(self, shape, device):
        self.proj, self.C = sw.Projections("channel_frequency8", shape, device), shape[0]
        self.index, self.M = self.proj.index.flatten(), self.proj.count
        d = self.index.numel()
        self.block = torch.repeat_interleave(torch.arange(self.M, device=device), self.proj.rank.long())
        self.Q = [torch.linalg.qr(torch.randn(d, d, generator=torch.Generator(device).manual_seed(1000 + r), device=device))[0] for r in range(DRAWS)]

    def transform(self, s: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return torch.fft.fft2(s.double(), norm="ortho").flatten(1), [s.flatten(1).float() @ q for q in self.Q]

    def pair(self, a, b) -> tuple[torch.Tensor, torch.Tensor]:
        """([n, C, 8], [n, draws, M]) of two transformed tensors."""
        sums = lambda v, idx: torch.zeros(len(v), self.M, dtype=torch.float64, device=v.device).index_add_(1, idx, v)  # noqa: E731
        fine = sums((a[0].conj() * b[0]).real, self.index)
        return fine.view(-1, self.C, sw.FINE), torch.stack([sums(p.double() * q.double(), self.block) for p, q in zip(a[1], b[1])], 1)


def tapped(backbone, alpha, W, t, z, y):
    """analysis.rollout_copies with a zero tap on every x_{k+1}: (sample, [x_0, v_0 .. v_{N-1}], taps)."""
    c = lambda v: v.to(z.dtype).view(-1, 1, 1, 1)  # noqa: E731
    x0 = c(1 - t[:, 0]) * z
    x, vs, taps = x0, [], []
    for k in range(W.shape[1]):
        d = checkpoint(lambda u, s: backbone.denoise(u, s, y), x / c(t[:, k]), c(level(t[:, k])), use_reentrant=False)
        vs.append((d - x) / c(1 - t[:, k]))
        x = c(alpha[:, k]) * x0 + sum(c(W[:, k, j]) * v for j, v in enumerate(vs))
        taps.append(torch.zeros_like(x, requires_grad=True))
        x = x + taps[-1]
    return backbone.sample_from(x / c(t[:, -1]), c(level(t[:, -1]))), [x0.detach()] + [v.detach() for v in vs], taps


def measure(backbone, cost, bank, cells: Cells, control: str, seed: int, costs: list[str], chunk: int) -> tuple[dict, dict]:
    saved = json.loads(Path(control).read_text())
    assert saved["seed"] == seed, (control, saved["seed"], seed)
    point = analysis.as_point(saved, backbone.device)
    vf, jac = analysis.detached(point.velocity()), analysis.jacobian(point)
    N, data = vf.n, held_out(backbone, seed)
    pairs = [(k, j) for k in range(N) for j in range(k + 2)]
    out = {o: dict(cells=[], random=[], own=[], J=[]) for o in costs}
    power, lams, sources, worst = ([], []), {o: [] for o in costs}, [], 0.0
    for b in range(BATCHES):
        z, y, ref = (data[k][b * BATCH:(b + 1) * BATCH] for k in ("noise", "label", "ref"))
        if "mmd" in costs:
            J, adjoint = analysis.mmd_value(cost, backbone, analysis.samples(backbone, vf, z, y), bank, grad=True)
            out["mmd"]["J"].append(J)
        mse = 0.0
        for i in range(0, BATCH, chunk):
            A, Wc, T = analysis.copies(vf, len(z[i:i + chunk]))
            x, src, taps = tapped(backbone, A, Wc, T, z[i:i + chunk], y[i:i + chunk])
            sources.append(torch.stack(src, 1).float())
            ts = [cells.transform(s) for s in src]
            own_power = [cells.pair(s, s) for s in ts]
            for part, q in zip(power, zip(*own_power)):
                part.append(torch.stack(q, 1).float().cpu())
            for o in costs:
                if o == "mse":
                    each = (x.double() - ref[i:i + chunk].double()).flatten(1).square().mean(1)
                    total, mse = each.sum(), mse + float(each.sum())
                else:
                    total = (cost.features(backbone, x, grad=True).double() * adjoint[i:i + chunk]).sum() * BATCH
                g = torch.autograd.grad(total, taps + [A, Wc, T], retain_graph=o != costs[-1], allow_unused=True)
                lam = [v.detach() for v in g[:N]]
                coef = [torch.zeros_like(v) if u is None else u for u, v in zip(g[N:], (A, Wc, T))]
                tl = [cells.transform(v) for v in lam]
                fine, rand = (torch.stack(v, 1) for v in zip(*[cells.pair(tl[k], ts[j]) for k, j in pairs]))
                want = torch.stack([coef[0][:, k] if j == 0 else coef[1][:, k, j - 1] for k, j in pairs], 1)
                worst = max(worst, *(float((got - want).abs().max() / want.abs().max()) for got in (fine.sum((2, 3)), *rand.sum(3).unbind(2))))
                out[o]["cells"].append(fine.float().cpu())
                out[o]["random"].append(rand.float().cpu())
                out[o]["own"].append((torch.cat([v.flatten(1) for v in coef], 1).double() @ jac).cpu())
                lams[o].append(torch.stack(lam, 1).float())
            del x, taps, g
        if "mse" in costs:
            out["mse"]["J"].append(mse / BATCH)
        print(f"{Path(control).stem} batch {b} worst scalar mismatch {worst:.1e}", flush=True)
    S = torch.cat(sources).flatten(2)
    arrays = dict(power=torch.cat(power[0]).numpy(), power_random=torch.cat(power[1]).numpy())
    for o in costs:
        L, gram, diag = torch.cat(lams[o]).flatten(2), [], []
        for k, j in pairs:
            H = (L[:, k].double() @ L[:, k].double().T) * (S[:, j].double() @ S[:, j].double().T)
            gram.append(H.view(BATCHES, BATCH, BATCHES, BATCH).sum((1, 3)).cpu())
            diag.append(H.diagonal().view(BATCHES, BATCH).sum(1).cpu())
        arrays.update({f"{o}_cells": torch.cat(out[o]["cells"]).numpy(), f"{o}_random": torch.cat(out[o]["random"]).numpy(),
                       f"{o}_own": torch.cat(out[o]["own"]).numpy(), f"{o}_J": np.array(out[o]["J"]),
                       f"{o}_gram": torch.stack(gram).numpy(), f"{o}_gram_diag": torch.stack(diag).numpy()})
    meta = dict(control=control, seed=seed, nfe=N, costs=costs, pairs=pairs, batches=BATCHES, batch=BATCH, draws=DRAWS,
                cell_ranks=cells.proj.rank.tolist(), shape=cells.proj.shape, own_coordinates=[c[2] for c in analysis.coordinates(point)],
                t=vf.t.tolist(), W=vf.W.tolist(), worst_scalar_mismatch=worst, trained_objective=saved.get("objective", "mmd"),
                trained_steps=saved["steps"], plain_name="gradient of structured operator weights at a trained scalar solver", registry_row="none")
    return arrays, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("sit", "edm2"), required=True)
    ap.add_argument("--costs", default="mmd")
    ap.add_argument("--controls", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out-names", nargs="+", required=True)
    ap.add_argument("--chunk", type=int, default=32)
    args = ap.parse_args()
    backbone = backbones.load(args.model, fast=False)
    endpoint.strict(backbone)
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(backbone.device).double()
    cells = Cells(tuple(backbone.split("val")["noise"].shape[1:]), backbone.device)
    OUT.mkdir(parents=True, exist_ok=True)
    for control, seed, name in zip(args.controls, args.seeds, args.out_names, strict=True):
        start = time.time()
        arrays, meta = measure(backbone, cost, bank, cells, control, seed, args.costs.split(","), args.chunk)
        np.savez(OUT / f"{name}.npz", **arrays)
        (OUT / f"{name}.json").write_text(json.dumps(stamp(dict(meta, model=args.model, seconds=round(time.time() - start))), indent=1))
        print(name, round(time.time() - start), "s", flush=True)
