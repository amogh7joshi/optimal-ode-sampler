"""Directive T PART 1: time split of one training step and of evaluation sampling, per speedup, with the correctness gate.

Training step (S2 under MMD, the shooting.optimize step, at the S2 Euler start, batch B of calib noises):
  rollout_fwd  frozen network forward through the sampler (checkpointed stages: inputs kept, activations dropped)
  decode_fwd   VAE decode of the samples;  dino_fwd  DINOv2-B features;  mmd  cubic MMD vs the teacher bank (fwd + bwd)
  dino_bwd, decode_bwd  backward through the feature network and the VAE;  rollout_bwd  backward through the sampler
                (recomputes each checkpointed network forward, then its backward)
  optimizer    Adam step;  ema  running average;  sync  the per-step host-device synchronisations (.item())
Each part is fenced by torch.cuda.synchronize() and timed with CUDA events (sum = 'parts'); 'step' is the same step without
fences (the real cost). Median over --steps timed steps after --warmup.
Evaluation (FID-50k pipeline of scripts/evaluate.py, per batch of --eval-batch): generation (no-grad rollout), decode to uint8,
Inception, DINOv2-L, host copy (I/O); reported per 1000 images.
Speedups (--config, comma list; 'fp32' = baseline: fp32 nets, TF32 off for the step, EDM2 use_fp16 off):
  tf32       TF32 matmuls / convolutions;  bf16  autocast bf16 for the frozen networks (sampler net, VAE, DINO);
  edm2fp16   EDM2's own fp16 U-Net (its default);  compile  torch.compile of the sampler network;
  sdpa       EDM2 attention through F.scaled_dot_product_attention (SiT already uses timm's fused attention);
  nockpt     no activation checkpointing in the rollout;  fusedadam  Adam(fused=True);  nosync  no .item() in the step;
  cachebank  bank self-term of the MMD computed once (the bank is constant);  batch<B>  training batch B;
  fchunk<C>  decode / feature batch C (default the backbone's: SiT 32, EDM2 2);  nodeckpt  no checkpointing of the decode +
  features (their activations kept for the backward);  chlast  VAE decoder in channels_last memory format.
Gate per config vs the fp32 baseline on the same batch and parameters: max abs diff of the sampler outputs, cosine of the
parameter gradient (>= 0.99 passes). Writes --out JSON.
"""
import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import endpoint  # noqa: E402
import objective  # noqa: E402
import shooting  # noqa: E402
from provenance import stamp  # noqa: E402


class Timer:
    def __init__(self, fence: bool):
        self.fence, self.parts = fence, {}

    def __call__(self, name):
        timer = self

        class Ctx:
            def __enter__(self):
                if timer.fence:
                    torch.cuda.synchronize()
                self.a = torch.cuda.Event(enable_timing=True)
                self.b = torch.cuda.Event(enable_timing=True)
                self.a.record()

            def __exit__(self, *exc):
                self.b.record()
                if timer.fence:
                    torch.cuda.synchronize()
                    timer.parts[name] = timer.parts.get(name, 0.0) + self.a.elapsed_time(self.b)
        return Ctx()


def patch_edm2_sdpa():
    """EDM2 Block attention through scaled_dot_product_attention (same math: softmax(q.k / sqrt(c)) v)."""
    import training.networks_edm2 as ne
    Block, normalize, mp_sum = ne.Block, ne.normalize, ne.mp_sum
    original = Block.forward

    def forward(self, x, emb):
        if self.num_heads == 0:
            return original(self, x, emb)
        x = ne.resample(x, f=self.resample_filter, mode=self.resample_mode)
        if self.flavor == "enc":
            if self.conv_skip is not None:
                x = self.conv_skip(x)
            x = normalize(x, dim=1)
        y = self.conv_res0(ne.mp_silu(x))
        c = self.emb_linear(emb, gain=self.emb_gain) + 1
        y = ne.mp_silu(y * c.unsqueeze(2).unsqueeze(3).to(y.dtype))
        y = self.conv_res1(y)
        if self.flavor == "dec" and self.conv_skip is not None:
            x = self.conv_skip(x)
        x = mp_sum(x, y, t=self.res_balance)
        y = self.attn_qkv(x)
        y = y.reshape(y.shape[0], self.num_heads, -1, 3, y.shape[2] * y.shape[3])
        q, k, v = normalize(y, dim=2).unbind(3)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)).transpose(-1, -2)
        y = self.attn_proj(y.reshape(*x.shape))
        x = mp_sum(x, y, t=self.attn_balance)
        if self.clip_act is not None:
            x = x.clip_(-self.clip_act, self.clip_act)
        return x
    return forward


FEATURE_CHUNK = [None]  # fchunk<N>: decode / feature batch (small GPUs only)


def setup(model: str, flags: set):
    backbone = backbones.load(model, fast=False)  # this harness applies each speedup itself
    if FEATURE_CHUNK[0]:
        backbone.feature_chunk = FEATURE_CHUNK[0]
    endpoint.strict(backbone)  # fp32 baseline: TF32 off, EDM2 fp16 off
    if "tf32" in flags:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if "edm2fp16" in flags and model.startswith("edm2"):
        for net in (backbone.net, backbone.guide):
            for m in net.modules():
                if hasattr(m, "use_fp16"):
                    m.use_fp16 = True
    if "sdpa" in flags and model.startswith("edm2"):
        fwd = patch_edm2_sdpa()
        for net in (backbone.net, backbone.guide):
            for m in net.modules():
                if type(m).__name__ == "Block":
                    m.forward = fwd.__get__(m)
    if "compile" in flags:
        if model.startswith("edm2"):
            backbone.net, backbone.guide = torch.compile(backbone.net), torch.compile(backbone.guide)
        else:
            backbone.net = torch.compile(backbone.net)
    if "chlast" in flags:
        backbone.vae = backbone.vae.to(memory_format=torch.channels_last)
    if "bf16" in flags:
        for name in ("denoise", "images"):
            fn = getattr(backbone, name)
            setattr(backbone, name, (lambda f: lambda *a, **k: _amp(f, *a, **k))(fn))
    return backbone


def _amp(f, *a, **k):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = f(*a, **k)
    return out.float()


class AmpFeatures(objective.Features):
    """DINOv2 features under bf16 autocast."""

    def __call__(self, images):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().__call__(images).float()


def make_cost(flags: set):
    cost = objective.DinoCost()
    cost.net = AmpFeatures() if "bf16" in flags else objective.Features()
    if "nodeckpt" in flags:
        net = cost.net
        net.of_samples = lambda backbone, x, grad=False: (torch.cat([net(backbone.images(c)) for c in x.split(backbone.feature_chunk)]) if grad
                                                          else objective.Features.of_samples(net, backbone, x, grad))
    return cost


class BankMMD:
    """mmd2 with the constant bank self-term computed once (cachebank)."""

    def __init__(self, bank):
        self.bank = bank
        d, m = bank.shape[1], len(bank)
        kyy = (bank @ bank.T / d + 1) ** 3
        self.yy = (kyy.sum() - kyy.trace()) / (m * (m - 1))

    def __call__(self, x, y=None):
        d, n = x.shape[1], len(x)
        kxx, kxy = (x @ x.T / d + 1) ** 3, (x @ self.bank.T / d + 1) ** 3
        return (kxx.sum() - kxx.trace()) / (n * (n - 1)) + self.yy - 2 * kxy.mean()


def step_parts(backbone, point, cost, bank, mmd, z, y, opt, params, ema, flags, fence=True):
    """One training step, fenced into parts (fence=True) or plain (fence=False). Returns (parts ms dict or None, loss)."""
    T = Timer(fence)
    ckpt = "nockpt" not in flags
    with T("rollout_fwd"):
        x = point.generate(backbone, z, y, grad=ckpt)  # grad only switches checkpointing; autograd is on either way
    if fence:  # split the feature pipeline and the backward into its parts
        xl = x.detach().requires_grad_()
        ck = (lambda fn, c: fn(c)) if "nodeckpt" in flags else (lambda fn, c: torch.utils.checkpoint.checkpoint(fn, c, use_reentrant=False))
        with T("decode_fwd"):
            imgs = torch.cat([ck(backbone.images, c) for c in xl.split(backbone.feature_chunk)])
        il = imgs.detach().requires_grad_()
        with T("dino_fwd"):
            f = torch.cat([ck(cost.net, c) for c in il.split(backbone.feature_chunk)])
        fl = f.detach().requires_grad_()
        with T("mmd"):
            loss = mmd(fl, bank)
            gf = torch.autograd.grad(loss, fl)[0]
        with T("dino_bwd"):
            f.backward(gf)
        with T("decode_bwd"):
            imgs.backward(il.grad)
        with T("rollout_bwd"):
            x.backward(xl.grad)
    else:
        loss = mmd(cost.features(backbone, x, grad=True), bank)
        loss.backward()
    with T("optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)
    with T("ema"):
        with torch.no_grad():
            for e, p in zip(ema, params):
                e.mul_(0.95).add_(p.detach(), alpha=0.05)
    with T("sync"):
        if "nosync" not in flags:
            loss.item()
            point.progress()
    return T.parts, loss


def gradient_and_output(backbone, point, cost, bank, mmd, z, y, flags):
    """(sampler output, flat parameter gradient) of one batch, no optimizer step."""
    ckpt = "nockpt" not in flags
    params = point.parameters()
    for p in params:
        p.grad = None
    x = point.generate(backbone, z, y, grad=ckpt)
    loss = mmd(cost.features(backbone, x, grad=True), bank)
    loss.backward()
    g = torch.cat([p.grad.reshape(-1) for p in params]).double()
    for p in params:
        p.grad = None
    return x.detach().double(), g, float(loss)


def train_profile(model, nfe, flags, batch, steps, warmup, base):
    backbone = setup(model, flags)
    if batch:
        backbone.train_batch = batch
    point = control_spaces.S2FullHistory.euler(backbone, nfe)
    params = point.parameters()
    opt = torch.optim.Adam(point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS), fused="fusedadam" in flags)
    ema = [p.detach().clone() for p in params]
    cost = make_cost(flags)
    bank = torch.load(backbone.data / "bank.pt").to("cuda")
    mmd = BankMMD(bank) if "cachebank" in flags else objective.mmd2
    data = backbone.split("calib_s123")
    gen = torch.Generator().manual_seed(0)
    idx = [torch.randperm(len(data["noise"]), generator=gen)[:backbone.train_batch].cuda() for _ in range(warmup + 2 * steps)]
    batch_of = lambda i: (data["noise"][idx[i]], None if data["label"] is None else data["label"][idx[i]])  # noqa: E731
    # gate on a fixed batch at the start point (before any step)
    zg, yg = data["noise"][:32], None if data["label"] is None else data["label"][:32]
    out, g, loss0 = gradient_and_output(backbone, point, cost, bank, mmd, zg, yg, flags)
    gate = None
    if base is not None:
        gate = dict(max_abs_diff=float((out - base["out"]).abs().max()), rel_rms_diff=float((out - base["out"]).square().mean().sqrt() / base["out"].square().mean().sqrt()),
                    grad_cosine=float(g @ base["g"] / (g.norm() * base["g"].norm())), loss=loss0, loss_fp32=base["loss"])
        gate["pass"] = gate["grad_cosine"] >= 0.99
    for i in range(warmup):
        step_parts(backbone, point, cost, bank, mmd, *batch_of(i), opt, params, ema, flags, fence=False)
    parts = [step_parts(backbone, point, cost, bank, mmd, *batch_of(warmup + i), opt, params, ema, flags, fence=True)[0] for i in range(steps)]
    torch.cuda.synchronize()
    plain = []
    for i in range(steps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        step_parts(backbone, point, cost, bank, mmd, *batch_of(warmup + steps + i), opt, params, ema, flags, fence=False)
        b.record()
        torch.cuda.synchronize()
        plain.append(a.elapsed_time(b))
    split = {k: st.median(p[k] for p in parts) for k in parts[0]}
    res = dict(model=model, nfe=nfe, flags=sorted(flags), batch=backbone.train_batch, step_ms=st.median(plain), step_ms_per_sample=st.median(plain) / backbone.train_batch,
               parts_ms=split, parts_sum_ms=sum(split.values()), peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gate=gate)
    return res, dict(out=out, g=g, loss=loss0)


@torch.no_grad()
def eval_profile(model, nfe, flags, eval_batch, n_batches, base):
    import metrics
    backbone = setup(model, flags)
    point = control_spaces.S2FullHistory.euler(backbone, nfe)
    vf = point.velocity()
    scorer = metrics.ImageScorer(backbone, dino=True)
    T = Timer(True)
    outs = []
    for i in range(n_batches + 1):
        index = torch.arange(i * eval_batch, (i + 1) * eval_batch)
        if i == 1:
            T.parts = {}
        with T("generation"):
            z, y = backbone.eval_inputs(index)
            x = control_spaces.vform.generate(backbone, vf, z, y)
        with T("decode"):
            img = torch.cat([backbone.outputs(c) for c in x.split(backbone.feature_chunk if FEATURE_CHUNK[0] else 64)])
        with T("inception"):
            pool, logits = scorer.net(img)
            scorer.pool.update(pool)
        with T("dino"):
            for part in img.split(64):
                xx = F.interpolate(part.float(), size=(224, 224), mode="bicubic", antialias=True) / 255
                scorer.dino.update(scorer.dino_net((xx - scorer.mean) / scorer.std))
        with T("io"):
            img.cpu()
        if i == 0:
            outs.append(x[:32].double())
    per1k = {k: v / (n_batches * eval_batch) * 1000 for k, v in T.parts.items()}
    gate = None
    if base is not None:
        gate = dict(max_abs_diff=float((outs[0] - base).abs().max()), rel_rms_diff=float((outs[0] - base).square().mean().sqrt() / base.square().mean().sqrt()))
    return dict(model=model, nfe=nfe, flags=sorted(flags), eval_batch=eval_batch, ms_per_1k=per1k, total_ms_per_1k=sum(per1k.values()),
                est_fid50k_min=sum(per1k.values()) * 50 / 60000, gate=gate), outs[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--configs", required=True, help="semicolon list of configs, each a comma list of flags; first must be fp32")
    ap.add_argument("--mode", choices=("train", "eval"), default="train")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--eval-batch", type=int, default=125)
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", help="fp32 reference outputs / gradient (.pt): written by the fp32 config, read by the others "
                                   "(one process per config keeps memory clean)")
    args = ap.parse_args()
    out = Path(args.out)
    results = json.loads(out.read_text())["results"] if out.exists() else []
    base = torch.load(args.base) if args.base and Path(args.base).exists() else None
    for cfg in args.configs.split(";"):
        flags = {f for f in cfg.split(",") if f and f != "fp32"}
        batch = next((int(f[5:]) for f in flags if f.startswith("batch")), None)
        fchunk = next((int(f[6:]) for f in flags if f.startswith("fchunk")), None)
        flags = {f for f in flags if not f.startswith("batch") and not f.startswith("fchunk")}
        FEATURE_CHUNK[0] = fchunk
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        try:
            if args.mode == "train":
                r, b = train_profile(args.model, args.nfe, flags, batch, args.steps, args.warmup, base)
            else:
                eb = batch or args.eval_batch
                r, b = eval_profile(args.model, args.nfe, flags, eb, args.eval_batches, base)
            if base is None:
                base = b
                if args.base:
                    torch.save(b, args.base)
            r.update(config=cfg, seconds=round(time.time() - start), gpu=torch.cuda.get_device_name())
        except Exception as e:  # an unsupported combination is reported, not fatal
            r = dict(config=cfg, error=f"{type(e).__name__}: {e}"[:500])
        results.append(r)
        print(json.dumps({k: r.get(k) for k in ("config", "step_ms", "total_ms_per_1k", "gate", "error")}), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stamp(dict(results=results, definitions=__doc__, plain_name="speed profile", registry_row="none")), indent=1))
        torch._dynamo.reset()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
