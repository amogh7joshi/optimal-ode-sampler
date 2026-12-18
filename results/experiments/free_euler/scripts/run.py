"""Plain Euler with decoupled steps: x_{k+1} = x_k + h_k v(x_k, tau_k), no past velocities.

Step lengths h_0..h_{N-1} and evaluation times tau_1..tau_{N-1} are learned independently (tau_0 is the start), so the
steps need not sum to the full interval and the network may be asked about another time than the state's own.
Flows step in t (total 1 by default); EDM2 steps down in sigma with slope (x - D) / sigma.

python results/experiments/free_euler/scripts/run.py --model sit --nfe 4 --seed 123
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "src")
import backbones
from metrics import Scorer
from objective import Features, mmd2

LR, EMA_DECAY = 0.05, 0.95


class FreeEuler:
    """Controls log h [N] and log sigma(tau) [N-1], initialised at the default Euler grid."""

    def __init__(self, backbone: backbones.Backbone, n: int):
        self.flow = isinstance(backbone, backbones.LatentFlow)
        grid = torch.tensor(backbone.grid(n), dtype=torch.float32, device="cuda")
        t = 1 / (1 + grid)
        self.a0, self.full = grid[0], 1.0 if self.flow else float(grid[0])
        self.params = [(t.diff() if self.flow else -grid.diff()).log().requires_grad_(), grid[1:-1].log().requires_grad_()]

    def rollout(self, backbone, z, y, grad=False):
        h, sigmas = self.params[0].exp(), torch.cat([self.a0[None], self.params[1].exp()])
        x = z if self.flow else self.a0 * z
        for k, s in enumerate(sigmas):
            def slope(x, s=s):
                if self.flow:
                    return backbone.velocity(x, 1 / (1 + s), y)
                return (backbone.denoise(x, s, y) - x) / s
            x = x + h[k] * (checkpoint(slope, x, use_reentrant=False) if grad else slope(x))
        return x

    def describe(self) -> dict:
        h, s = (p.detach().exp().cpu() for p in self.params)
        times = (1 / (1 + s)).tolist() if self.flow else s.tolist()
        start = 0.0 if self.flow else float(self.a0)
        reached = torch.cat([h.new_zeros(1), h.cumsum(0)]) if self.flow else float(self.a0) - torch.cat([h.new_zeros(1), h.cumsum(0)])
        return dict(h=h.tolist(), tau=[start] + times, accumulated=reached.tolist(), sum_h_over_full=float(h.sum()) / self.full)


@torch.no_grad()
def cost(sampler, backbone, features, bank, data):
    size, label = backbone.sample_batch, data["label"]
    x = torch.cat([sampler.rollout(backbone, data["noise"][i:i + size], label[i:i + size]) for i in range(0, len(label), size)])
    return float(mmd2(features.of_samples(backbone, x).double(), bank.double()))


def main(model: str, nfe: int, seed: int, count: int, minutes: float | None) -> None:
    backbone, features = backbones.load(model), Features()
    data, test, bank = backbone.split(f"calib_s{seed}"), backbone.split("test"), torch.load(backbone.data / "bank.pt").cuda()
    sampler = FreeEuler(backbone, nfe)
    result = dict(model=model, nfe=nfe, seed=seed, init=sampler.describe(), init_heldout_cost=cost(sampler, backbone, features, bank, test))
    print(json.dumps(result), flush=True)
    opt = torch.optim.Adam(sampler.params, lr=LR)
    gen, ema, trace = torch.Generator().manual_seed(seed), None, []
    start, step = time.time(), 0
    while time.time() - start < 60 * (minutes or backbone.train_minutes):
        idx = torch.randperm(len(data["noise"]), generator=gen)[:backbone.train_batch].cuda()
        x = sampler.rollout(backbone, data["noise"][idx], data["label"][idx], grad=True)
        loss = mmd2(features.of_samples(backbone, x, grad=True), bank) / result["init_heldout_cost"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        now = [p.detach().clone() for p in sampler.params]
        ema = now if ema is None else [EMA_DECAY * e + (1 - EMA_DECAY) * p for e, p in zip(ema, now)]
        step += 1
        if step % 25 == 0:
            trace.append(dict(step=step, loss=loss.item(), **sampler.describe()))
            print(json.dumps(trace[-1]), flush=True)
    with torch.no_grad():
        for p, e in zip(sampler.params, ema):
            p.copy_(e)
    result.update(steps=step, learned=sampler.describe(), heldout_cost=cost(sampler, backbone, features, bank, test), trace=trace)
    out = Path(f"results/experiments/free_euler/{model}_N{nfe}_s{seed}.json")
    out.write_text(json.dumps(result, indent=1))
    del features, opt
    torch.cuda.empty_cache()
    scorer = Scorer(backbone)
    with torch.no_grad():
        for index in torch.arange(count).split(backbone.sample_batch):
            z, y = backbone.eval_inputs(index)
            scorer.update(backbone.pixels(sampler.rollout(backbone, z, y)), y)
    result["scores"] = scorer.result()
    out.write_text(json.dumps(result, indent=1))
    print("DONE", json.dumps({k: v for k, v in result.items() if k != "trace"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("sit", "edm2"), required=True)
    ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--count", type=int, default=50000)
    ap.add_argument("--minutes", type=float)
    main(**vars(ap.parse_args()))
