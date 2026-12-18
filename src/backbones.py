"""Frozen pretrained models behind one interface.

Every backbone is a denoiser in the variance-exploding frame: denoise(u, sigma, label) predicts the clean sample from
u = clean + sigma * noise. Flow models (t = 0 noise, t = 1 data) use sigma = (1 - t) / t and u = x_t / t.
"""
import importlib.util
import inspect
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from objective import DinoCost, FeatureCost, PointCost

ROOT = Path(__file__).resolve().parents[1]
DATA, THIRD_PARTY = ROOT / "data", ROOT / "third_party"
WEIGHTS = DATA / "models"
NULL_CLASS = 1000
VAL_SEED, VAL_COUNT = 9000000, 10000  # the paper's FID-10k validation noise (final_ours selection); unused by every other split
SIT_GUIDANCES = (1.0, 1.375, 2.0, 3.0)  # CFG ablation backbones sit_cfg<g> (data/training/sit_cfg<g>; 1.375 is sit's data/training/sit)


def file_module(name: str, path: Path):
    """Import one third-party file without putting its folder on sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seeded_normal(seeds: torch.Tensor, shape: tuple[int, ...], classes: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-seed CUDA noise (and class draw), as in the EDM / EDM2 generate scripts."""
    gens = [torch.Generator("cuda").manual_seed(int(s) % (1 << 32)) for s in seeds]
    z = torch.stack([torch.randn(shape, generator=g, device="cuda") for g in gens])
    y = torch.stack([torch.randint(classes, (), generator=g, device="cuda") for g in gens]) if classes else None
    return z, y


class Backbone:
    """Defaults shared by all backbones; subclasses supply the sample-space hooks cost(), scorer() and outputs()."""

    a0, a_end = 80.0, 0.002
    train_batch, train_minutes, sample_batch = 32, 25.0, 125
    tf32 = False  # TF32 matmuls; on for the large image nets, off for small ones whose training it stalls (2-D toys)
    dataset, device = "", "cuda"

    def __init__(self, name: str):
        self.name, self.data = name, DATA / "training" / name
        self.references = DATA / "references" / (self.dataset or name)

    def grid(self, n: int) -> np.ndarray:
        """Initial noise levels a_0..a_N: the EDM rho-7 schedule."""
        ends = self.a0 ** (1 / 7), self.a_end ** (1 / 7)
        return (ends[0] + np.arange(n + 1) / n * (ends[1] - ends[0])) ** 7

    def denoise(self, u: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    def sample_from(self, u: torch.Tensor, a_end: torch.Tensor) -> torch.Tensor:
        """Map the final tableau state to the model's own sample space."""
        return u

    def state_row(self, row: torch.Tensor) -> torch.Tensor:
        """Final tableau row (noise coefficient first) whose sample_from is the sample given by row; inverts sample_from."""
        return row

    def cost(self):
        """Training cost object: features(backbone, x, grad) and mmd(x, y)."""
        raise NotImplementedError

    def scorer(self, dino: bool = True):
        """Evaluation scorer: update(outputs()) per batch, result() at the end."""
        raise NotImplementedError

    def outputs(self, x: torch.Tensor) -> torch.Tensor:
        """Final samples as the scorer consumes them."""
        raise NotImplementedError

    def eval_inputs(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Noise and labels of the evaluation set."""
        raise NotImplementedError

    def val_inputs(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Noise and labels of the FID-10k validation set (VAL_SEED; at most VAL_COUNT for generator-drawn sets)."""
        raise NotImplementedError

    def split(self, name: str) -> dict[str, torch.Tensor]:
        """Training data: dict(noise, label, ref); split is calib_s<seed>, val or test."""
        d = torch.load(self.data / f"{name}.pt")
        return {k: v.to(self.device) if v is not None else None for k, v in d.items()}


class ImageBackbone(Backbone):
    """A backbone whose samples are decoded to images and judged by DINOv2 features and the image metrics."""

    feature_chunk, tf32, feature_ckpt, amp, decode_chunk = 32, True, True, False, 64

    def images(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable decode to images in [0, 1]."""
        raise NotImplementedError

    def pixels(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 NCHW images."""
        return (self.images(x) * 255).round().to(torch.uint8)

    def cost(self, features: str = "dino") -> DinoCost:
        """features: a network of objective.FEATURES (default DINOv2, the training cost)."""
        return DinoCost() if features == "dino" else FeatureCost(features)

    def scorer(self, dino: bool = True):
        from metrics import ImageScorer  # metrics imports this module

        return ImageScorer(self, dino)

    def outputs(self, x):
        """uint8 images, decoded in chunks of decode_chunk (bounds the VAE's peak memory; same images)."""
        return torch.cat([self.pixels(c) for c in x.split(self.decode_chunk)])


class LatentFlow(ImageBackbone):
    """Class-conditional ImageNet-256 flow in the SD-VAE latent space, classifier-free guidance on all channels.

    sit_cfg<g> (g in SIT_GUIDANCES): SiT-XL/2 at guidance g with the teacher data of that guidance (sit_cfg1.375 = sit)."""

    a0, a_end = 1e4, 1e-5
    dataset = "imagenet256"

    def __init__(self, name: str, guidance: float = 1.375):
        super().__init__(name)
        sys.modules.setdefault("flash_attn", None)  # diffusers rejects the installed flash-attn
        from diffusers import AutoencoderKL  # must follow the flash_attn mask above

        if name.startswith("sit_cfg"):
            guidance = float(name.removeprefix("sit_cfg"))
            self.data = DATA / "training" / ("sit" if guidance == 1.375 else name)
        self.guidance = guidance
        self.net = (self.load_sit() if name == "sit" or name.startswith("sit_cfg") else self.load_flowdcn()).cuda().eval().requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").cuda().eval().requires_grad_(False)
        if name == "flowdcn":
            self.train_batch, self.train_minutes = 16, 24.0
        else:
            self.train_minutes = 30.0

    def load_sit(self) -> torch.nn.Module:
        net = file_module("sit_models", THIRD_PARTY / "SiT" / "models.py").SiT_XL_2(input_size=32, num_classes=1000, learn_sigma=True)
        state = torch.load(WEIGHTS / "sit" / "SiT-XL-2-256x256.pt", map_location="cpu")
        net.load_state_dict(state.get("ema", state))
        return net

    def load_flowdcn(self) -> torch.nn.Module:
        sys.path.insert(0, str(THIRD_PARTY / "FlowDCN"))
        from src.models.flowdcn import FlowDCN  # FlowDCN's own "src" package, only importable from its repo

        net = FlowDCN(input_size=32, patch_size=2, in_channels=4, num_groups=16, hidden_size=1152, num_blocks=28, num_classes=1000, learn_sigma=True)
        ema = torch.load(WEIGHTS / "flowdcn" / "FlowDCN-XL-2M-R256.pth", map_location="cpu", mmap=True, weights_only=False)["optimizer_states"][0]["ema"]
        for p, w in zip(net.parameters(), ema, strict=True):
            p.data.copy_(w)
        return net

    def grid(self, n: int) -> np.ndarray:
        """Uniform flow time t = k / N."""
        return np.array([self.a0] + [(n - k) / k for k in range(1, n)] + [self.a_end])

    def velocity(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """t: one time, or one per sample (any shape with len(x) elements; analysis.py's per-sample controls)."""
        t = t.reshape(-1).expand(len(x))
        if self.guidance == 1:
            return self.net(x, t, y)
        cond, uncond = self.net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, NULL_CLASS)])).chunk(2)
        return uncond + self.guidance * (cond - uncond)

    def denoise(self, u, sigma, y):
        t = 1 / (1 + sigma)
        x = u * t
        return x + (1 - t) * self.velocity(x, t, y)

    def denoise_parts(self, u, sigma, y):
        """(D, D^c - D^u): the guided denoiser output (bitwise as denoise) and the conditional minus unconditional output
        (src/relaxed_guidance.py). D = s D^c + (1 - s) D^u with s = self.guidance."""
        assert self.guidance != 1, "unguided: no conditional / unconditional pair"
        t = 1 / (1 + sigma)
        x = u * t
        tt = t.reshape(-1).expand(len(x))
        cond, uncond = self.net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, torch.full_like(y, NULL_CLASS)])).chunk(2)
        return x + (1 - t) * (uncond + self.guidance * (cond - uncond)), (1 - t) * (cond - uncond)

    def sample_from(self, u, a_end):
        return u / (1 + a_end)

    def state_row(self, row):
        return row / (1 - row[0])

    def images(self, x):
        return (self.vae.decode(x / 0.18215).sample / 2 + 0.5).clamp(0, 1)

    def eval_inputs(self, index):
        if not hasattr(self, "noise"):
            self.noise = torch.randn(50000, 4, 32, 32, generator=torch.Generator().manual_seed(20))
        return self.noise[index].cuda(), (index % 1000).cuda()

    def val_inputs(self, index):
        """make_pairs(VAL_SEED, VAL_COUNT, balanced=True) of the final_ours selection: one generator, label = index % 1000."""
        if not hasattr(self, "val_noise"):
            self.val_noise = torch.randn(VAL_COUNT, 4, 32, 32, generator=torch.Generator().manual_seed(VAL_SEED))
        return self.val_noise[index].cuda(), (index % 1000).cuda()


class Edm2(ImageBackbone):
    """EDM2-S ImageNet-512 latent diffusion with autoguidance-style guidance (guid-fid preset: w = 1.4)."""

    feature_chunk, sample_batch = 2, 64
    dataset = "imagenet512"

    def __init__(self, name: str, guidance: float = 1.4):
        super().__init__(name)
        os.environ.setdefault("DNNLIB_CACHE_DIR", str(WEIGHTS / "edm2" / "cache"))
        sys.modules.setdefault("flash_attn", None)
        sys.path.insert(0, str(THIRD_PARTY / "edm2"))
        with open(WEIGHTS / "edm2" / "edm2-img512-s-2147483-0.025.pkl", "rb") as f:
            main = pickle.load(f)
        with open(WEIGHTS / "edm2" / "edm2-img512-xs-uncond-2147483-0.025.pkl", "rb") as f:
            self.guide = pickle.load(f)["ema"].cuda().requires_grad_(False)
        self.net, self.guidance, self.encoder = main["ema"].cuda().requires_grad_(False), guidance, main["encoder"]
        self.encoder.init("cuda")
        self.vae = self.encoder._vae.requires_grad_(False)
        self.scale, self.bias = (torch.tensor(v, device="cuda").view(1, -1, 1, 1) for v in (self.encoder.scale, self.encoder.bias))

    def denoise(self, u, sigma, y):
        y = torch.nn.functional.one_hot(y, 1000).float()
        return self.guide(u, sigma, y).float().lerp(self.net(u, sigma, y).float(), self.guidance)

    def denoise_parts(self, u, sigma, y):
        """(D, D^main - D^guide): the autoguided output (bitwise as denoise) and the main minus guiding model output
        (src/relaxed_guidance.py). D = w D^main + (1 - w) D^guide with w = self.guidance."""
        y = torch.nn.functional.one_hot(y, 1000).float()
        guide, main = self.guide(u, sigma, y).float(), self.net(u, sigma, y).float()
        return guide.lerp(main, self.guidance), main - guide

    def images(self, x):
        return self.vae.decode((x - self.bias) / self.scale)["sample"].clamp(0, 1)

    def pixels(self, x):
        return (self.images(x) * 255).to(torch.uint8)

    def eval_inputs(self, index):
        return seeded_normal(index, (4, 64, 64), classes=1000)

    def val_inputs(self, index):
        """Per-seed noise and class of seeds VAL_SEED + index (final_ours/edm2 val10k: 9000000-9009999)."""
        return seeded_normal(index + VAL_SEED, (4, 64, 64), classes=1000)


class PixelEdm(ImageBackbone):
    """Unconditional EDM pixel diffusion: cifar10 (32 px), ffhq and afhqv2 (64 px)."""

    sample_batch = 250

    def __init__(self, name: str):
        super().__init__(name)
        sys.path.insert(0, str(THIRD_PARTY / "edm"))
        with open(WEIGHTS / "edm" / f"edm-{name}-{32 if name == 'cifar10' else 64}x{32 if name == 'cifar10' else 64}-uncond-vp.pkl", "rb") as f:
            self.net = pickle.load(f)["ema"].cuda().eval().requires_grad_(False)

    def denoise(self, u, sigma, y):
        return self.net(u, sigma, class_labels=None)

    def images(self, x):
        return (x / 2 + 0.5).clamp(0, 1)

    def eval_inputs(self, index):
        return seeded_normal(index, (3, self.net.img_resolution, self.net.img_resolution))

    def val_inputs(self, index):
        return seeded_normal(index + VAL_SEED, (3, self.net.img_resolution, self.net.img_resolution))


class ToyMLP(torch.nn.Module):
    """Time-conditioned MLP of the toy experiments; load_state_dict rebuilds the width and depth of the checkpoint."""

    def __init__(self, width: int = 256, depth: int = 3):
        super().__init__()
        self.build(width, depth)
        self.register_buffer("fr", torch.exp(torch.linspace(0, math.log(1000), 16)))

    def build(self, width: int, depth: int) -> None:
        layers = [torch.nn.Linear(2 + 32, width), torch.nn.SiLU()]
        for _ in range(depth - 1):
            layers += [torch.nn.Linear(width, width), torch.nn.SiLU()]
        self.f = torch.nn.Sequential(*layers, torch.nn.Linear(width, 2))

    def load_state_dict(self, sd, *args, **kwargs):
        weights = [v for n, v in sd.items() if n.startswith("f.") and n.endswith(".weight")]
        self.build(weights[0].shape[0], len(weights) - 1)
        return super().load_state_dict(sd, *args, **kwargs)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        e = c[:, None] * self.fr[None]
        return self.f(torch.cat([x, torch.sin(e), torch.cos(e)], 1))


class Toy2D(Backbone):
    """Frozen 2-D toy denoisers (flow or diffusion MLP) on a synthetic dataset, named toy_<dataset>_<flow|diffusion>."""

    train_batch, train_minutes, sample_batch = 512, 5.0, 5000
    eval_count = 100000

    def __init__(self, name: str):
        dataset, self.kind = name.removeprefix("toy_").rsplit("_", 1)
        self.dataset = f"toy_{dataset}"
        super().__init__(name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = ToyMLP()
        self.net.load_state_dict(torch.load(WEIGHTS / "toy2d" / "base512" / dataset / "nets.pt", map_location="cpu")[self.kind])
        self.net = self.net.to(self.device).eval().requires_grad_(False)

    def denoise(self, u, sigma, y):
        s = torch.as_tensor(sigma, dtype=torch.float32, device=u.device)
        if self.kind == "flow":  # VE coordinates u = x_t / t, sigma = (1 - t) / t
            t = 1 / (1 + s)
            xt = t * u
            return xt + (1 - t) * self.net(xt, t.reshape(-1).expand(u.shape[0]))
        cs, co, ci = 1 / (s**2 + 1), s / (s**2 + 1).sqrt(), 1 / (s**2 + 1).sqrt()  # unit data std
        return cs * u + co * self.net(ci * u, (s.log() / 4).reshape(-1).expand(u.shape[0]))

    def velocity(self, x: torch.Tensor, t: torch.Tensor, y: None) -> torch.Tensor:
        """Flow velocity at flow time t (flow toys only)."""
        assert self.kind == "flow", "diffusion toys have no velocity"
        return self.net(x, torch.as_tensor(t, dtype=torch.float32, device=x.device).reshape(-1).expand(x.shape[0]))

    def cost(self) -> PointCost:
        return PointCost()

    def scorer(self, dino: bool = True):
        from metrics import PointScorer

        return PointScorer(self)

    def outputs(self, x):
        return x.float()

    def eval_inputs(self, index):
        if not hasattr(self, "noise"):
            self.noise = torch.randn(self.eval_count, 2, generator=torch.Generator().manual_seed(101))
        return self.noise[index].to(self.device), None

    def val_inputs(self, index):
        if not hasattr(self, "val_noise"):
            self.val_noise = torch.randn(VAL_COUNT, 2, generator=torch.Generator().manual_seed(VAL_SEED))
        return self.val_noise[index].to(self.device), None


TOY_DATASETS = ("moons", "eight_gaussians", "checkerboard", "two_spirals")
BACKBONES = dict(sit=LatentFlow, flowdcn=LatentFlow, edm2=Edm2, cifar10=PixelEdm, ffhq=PixelEdm, afhqv2=PixelEdm)
BACKBONES.update({f"toy_{d}_{m}": Toy2D for d in TOY_DATASETS for m in ("flow", "diffusion")})
BACKBONES.update({f"sit_cfg{g}": LatentFlow for g in SIT_GUIDANCES})


def nominal_guidance(name: str | None) -> float | None:
    """Guidance a backbone name runs at (its constructor default, or g of sit_cfg<g>); None for unguided or unknown names."""
    if name not in BACKBONES:
        return None
    if name.startswith("sit_cfg"):
        return float(name.removeprefix("sit_cfg"))
    p = inspect.signature(BACKBONES[name].__init__).parameters.get("guidance")
    return None if p is None else p.default


def at_guidance(name: str, guidance: float | None) -> str:
    """The backbone name of model family `name` at `guidance` (its teacher data included); None keeps name."""
    if guidance is None or nominal_guidance(name) == float(guidance):
        return name
    assert name == "sit" or name.startswith("sit_cfg"), f"no teacher data of {name} at other guidances"
    assert float(guidance) in SIT_GUIDANCES, f"sit teacher data exists for guidance {SIT_GUIDANCES}"
    return f"sit_cfg{float(guidance)}"


FAST = os.environ.get("OC_FAST", "1") != "0"  # Directive T speed defaults (results/experiments/speed); OC_FAST=0 = the old fp32/fp16 path


def load(name: str, fast: bool | None = None) -> Backbone:
    torch.backends.cuda.matmul.allow_tf32 = BACKBONES[name].tf32
    backbone = BACKBONES[name](name)
    if FAST if fast is None else fast:
        speedup(backbone)
    return backbone


def amp_call(backbone, fn):
    """fn under bf16 autocast while backbone.amp is set (read at call time, so endpoint.strict can switch it off); float32 out."""
    def call(*args, **kwargs):
        if not getattr(backbone, "amp", False):
            return fn(*args, **kwargs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn(*args, **kwargs)
        return tuple(v.float() for v in out) if isinstance(out, tuple) else out.float()
    return call


def speedup(backbone: Backbone) -> None:
    """The speedups that passed the gate of results/experiments/speed (Directive T PART 1); speed_tag() names them.
    Image backbones: bf16 autocast for the frozen sampler network, the VAE decode and the DINOv2 training features (backbone.amp),
    TF32 for cuDNN too. SiT: torch.compile of the network, decode / features in chunks of 16 without checkpointing.
    EDM2: bf16 autocast instead of its own fp16 U-Net (which fails the gradient gate), attention through
    scaled_dot_product_attention, decode / features in chunks of 8 (checkpointed). Other backbones: unchanged."""
    if not isinstance(backbone, ImageBackbone) or not isinstance(backbone, (LatentFlow, Edm2)):
        return
    torch.backends.cudnn.allow_tf32 = True
    backbone.amp, backbone.speed = True, ["bf16_autocast", "tf32"]
    for name in ("denoise", "denoise_parts", "images"):
        setattr(backbone, name, amp_call(backbone, getattr(backbone, name)))
    if isinstance(backbone, LatentFlow) and backbone.name != "flowdcn":
        backbone.net = torch.compile(backbone.net)
        backbone.feature_chunk, backbone.feature_ckpt = 16, False
        backbone.speed += ["compile", "feature_chunk16", "no_feature_checkpoint"]
    elif isinstance(backbone, Edm2):
        for net in (backbone.net, backbone.guide):
            for m in net.modules():
                if hasattr(m, "use_fp16"):
                    m.use_fp16 = False
                if type(m).__name__ == "Block" and getattr(m, "num_heads", 0):
                    m.forward = edm2_sdpa_forward.__get__(m)
        backbone.feature_chunk, backbone.decode_chunk = 8, 16
        backbone.speed += ["sdpa", "feature_chunk8", "decode_chunk16"]


def speed_tag(backbone) -> list[str]:
    return list(getattr(backbone, "speed", []))


def edm2_sdpa_forward(self, x, emb):
    """third_party/edm2 training/networks_edm2.Block.forward with its attention through F.scaled_dot_product_attention (same
    math, softmax(q.k / sqrt(c)) v); eval mode only (no dropout)."""
    import training.networks_edm2 as ne
    x = ne.resample(x, f=self.resample_filter, mode=self.resample_mode)
    if self.flavor == "enc":
        if self.conv_skip is not None:
            x = self.conv_skip(x)
        x = ne.normalize(x, dim=1)
    y = self.conv_res0(ne.mp_silu(x))
    c = self.emb_linear(emb, gain=self.emb_gain) + 1
    y = ne.mp_silu(y * c.unsqueeze(2).unsqueeze(3).to(y.dtype))
    y = self.conv_res1(y)
    if self.flavor == "dec" and self.conv_skip is not None:
        x = self.conv_skip(x)
    x = ne.mp_sum(x, y, t=self.res_balance)
    y = self.attn_qkv(x)
    y = y.reshape(y.shape[0], self.num_heads, -1, 3, y.shape[2] * y.shape[3])
    q, k, v = ne.normalize(y, dim=2).unbind(3)
    y = torch.nn.functional.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)).transpose(-1, -2)
    y = self.attn_proj(y.reshape(*x.shape))
    x = ne.mp_sum(x, y, t=self.attn_balance)
    if self.clip_act is not None:
        x = x.clip_(-self.clip_act, self.clip_act)
    return x
