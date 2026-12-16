"""Parameterization ablation on SiT-XL/2: train one coordinate system with the shared objective, data order and budget.

python results/experiments/parameterization/scripts/run.py verify
python results/experiments/parameterization/scripts/run.py train --kind w --nfe 4 --seed 123 --lr 0.005
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path[:0] = ["src", "results/experiments/parameterization/scripts"]
import backbones
import params
import tableau
from objective import Features, mmd2

OUT, EMA_DECAY = Path("results/experiments/parameterization"), 0.95
STEPS, VAL_EVERY = {4: 800, 6: 580}, 25
END = 1 / (1 + 1e-5)


def sample(backbone, W, data, idx=None, grad=False):
    z, y = (data["noise"], data["label"]) if idx is None else (data["noise"][idx], data["label"][idx])
    parts = [params.rollout(lambda x, t, y=yb: backbone.velocity(x, t, y), zb, W, grad) for zb, yb in zip(z.split(125), y.split(125))]
    return torch.cat(parts)


@torch.no_grad()
def cost(backbone, features, bank, W, data) -> float:
    return float(mmd2(features.of_samples(backbone, sample(backbone, W, data)).double(), bank.double()))


def verify() -> None:
    """Algebraic round trips, identical initial rollouts, and agreement with the project's data-prediction rollout."""
    torch.manual_seed(0)
    worst = 0.0
    for n in (4, 6):
        for _ in range(200):
            h = torch.rand(n, dtype=params.F64) + 0.1
            h = h / h.sum() * 0.97
            c = torch.randn(n, n, dtype=params.F64).tril(-1)
            W = h[:, None] * (c + torch.diag(1 - c.sum(1)))
            a, B = params.w_to_tableau(W)
            assert torch.allclose(B.sum(1), torch.ones(n, dtype=params.F64))
            worst = max(worst, float((params.tableau_to_w(a, B) - W).abs().max()), *(float((K(W, 1.0).weights() - W).abs().max()) for K in params.KINDS.values()))
    print(f"VERIFY W -> every parameterization -> W, 400 random samplers: max abs error {worst:.2e}")
    backbone = backbones.load("sit")
    val = {k: v[:64] for k, v in backbone.split("val").items()}
    with torch.no_grad():
        for n in (4, 6):
            xs = {k: sample(backbone, K(params.euler(n, END), 1.0).weights(), val) for k, K in params.KINDS.items()}
            x, h = val["noise"], 1 / n
            for k in range(n):
                x = x + h * backbone.velocity(x, torch.tensor(k / n, device="cuda"), val["label"])
            rel = lambda p, q: float((p - q).norm() / q.norm())
            print(f"VERIFY N{n} initial rollouts vs hc: w {rel(xs['w'], xs['hc']):.2e}, data {rel(xs['data'], xs['hc']):.2e}; hc vs plain Euler {rel(xs['hc'], x):.2e}")
            a, B, _ = tableau.load(f"results/experiments/final_ours/sit/controls/B_N{n}_s123_ema.json")
            old = backbone.sample_from(tableau.rollout(lambda u, s: backbone.denoise(u, s, val["label"]), val["noise"], a, B), a[-1])
            full = B[1:].double()
            full[range(n), range(n)] += 1 - full.sum(1)
            new = sample(backbone, params.tableau_to_w(a[1:].double(), full), val)
            print(f"VERIFY N{n} learned control: velocity rollout vs project data-prediction rollout {rel(new, old):.2e}")


def train(kind: str, nfe: int, seed: int, lr: float) -> None:
    backbone, features = backbones.load("sit"), Features()
    data, val, test, bank = backbone.split(f"calib_s{seed}"), backbone.split("val"), backbone.split("test"), torch.load(backbone.data / "bank.pt").cuda()
    sampler = params.KINDS[kind](params.euler(nfe, END), lr)
    opt = torch.optim.Adam([dict(params=[p], lr=r) for p, r in zip(sampler.params, sampler.lrs)])
    first = cost(backbone, features, bank, sampler.weights(), val)
    log = dict(step=[], loss=[], grad_native=[], grad_w=[], projected=[])
    curve = [dict(step=0, val=first, val_ema=first, map_condition=params.map_condition(sampler), W=sampler.weights().tolist())]
    gen, ema, start = torch.Generator().manual_seed(seed), None, time.time()
    for step in range(1, STEPS[nfe] + 1):
        idx = torch.randperm(len(data["noise"]), generator=gen)[:backbone.train_batch].cuda()
        W = sampler.weights()
        W.retain_grad()
        loss = mmd2(features.of_samples(backbone, sample(backbone, W, data, idx, grad=True), grad=True), bank) / first
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        native = torch.cat([p.grad.flatten() for p in sampler.params]).norm()
        for key, value in zip(log, (step, loss.item(), native.item(), W.grad.tril().norm().item(), sampler.project())):
            log[key].append(value)
        now = [p.detach().clone() for p in sampler.params]
        ema = now if ema is None else [EMA_DECAY * e + (1 - EMA_DECAY) * p for e, p in zip(ema, now)]
        if step % VAL_EVERY == 0 or step == STEPS[nfe]:
            raw, condition, W = cost(backbone, features, bank, sampler.weights(), val), params.map_condition(sampler), sampler.weights().tolist()
            with torch.no_grad():
                for p, e in zip(sampler.params, ema):
                    p.copy_(e)
                averaged = cost(backbone, features, bank, sampler.weights(), val)
                final = sampler.weights().clone()
                for p, e in zip(sampler.params, now):
                    p.copy_(e)
            curve.append(dict(step=step, val=raw, val_ema=averaged, map_condition=condition, W=W))
            print(f"step {step} loss {loss.item():.4f} val {raw:.3e} ema {averaged:.3e} t_N {float(final.sum()):.4f} projected {sum(log['projected'])} {time.time() - start:.0f}s", flush=True)
    name = f"{kind}_N{nfe}_s{seed}_lr{lr:g}"
    t = params.times(final)
    result = dict(kind=kind, nfe=nfe, seed=seed, lr=lr, steps=step, heldout=cost(backbone, features, bank, final, test), val_ema=averaged, val_best=min(c["val_ema"] for c in curve),
                  W=final.tolist(), t=t.tolist(), min_step=float(t.diff().min()), projections=sum(log["projected"]), seconds=time.time() - start, curve=curve, log=log)
    (OUT / f"{name}.json").write_text(json.dumps(result))
    a, B = params.w_to_tableau(final)
    tableau.save(OUT / "controls" / f"{name}.json", torch.cat([a.new_tensor([backbone.a0]), a]), torch.cat([B.new_zeros(1, nfe), B]), model="sit", nfe=nfe, seed=seed, kind=kind, lr=lr)
    print("DONE", name, "heldout", result["heldout"], "val_ema", averaged, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("verify", "train"))
    ap.add_argument("--kind", choices=params.KINDS)
    ap.add_argument("--nfe", type=int, choices=STEPS)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--lr", type=float, default=1.0, help="step for w; multiplier on the project's 0.05 / 0.02 for hc and data")
    args = ap.parse_args()
    verify() if args.command == "verify" else train(args.kind, args.nfe, args.seed, args.lr)
