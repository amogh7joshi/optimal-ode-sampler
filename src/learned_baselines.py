"""Learned few-step baselines run through their official code, on any backbone, read off as tableaus.

Each method trains with its official code and recipe and samples with its official sampler. The backbone's VE
denoiser is wrapped (never edited) into the interface each code expects: an EDM network net(x, sigma, class_labels)
for diff-sampler (GITS, AMED), LD3 and GAS; a flow velocity v(x, t, labels) for NeuralSolver (DSS) and BezierFlow.
Tensors are [B, C, H, W]; 2-D toy points travel as [B, 2, 1, 1]. Unconditional backbones get dummy labels, and
guidance stays inside the backbone (the official codes run with guidance 1, or see identical halves).

Every sampler except AMED is linear in the noise and the past network outputs, so running it on Tracer basis vectors
reads off its tableau (a, B, s), and evaluation goes through the shared tableau.rollout. The evaluation level s_k may
differ from the noise coefficient a_k (LD3's and BezierFlow's second time grid, GAS's time shifts, DSS's free weights).
Flow-time samplers start at t = 0 (sigma = infinity); the read-off evaluates that stage at sigma = BIG instead. AMED
predicts its intermediate levels per sample from U-Net features, so it is no shared tableau: its control points to the
trained predictor and evaluation calls the official sampler.

Methods, designed for, official entry points, recipe:
- gits (diffusion): diff-sampler/gits-main gits_utils.get_dp_list (iPNDM teacher on 61 levels, 'dev' cost, coeff 1.15,
  256 warm-up trajectories in batches of 64, no AFS), then solvers.ipndm_sampler (max order 4). README / sample.py.
- ld3 (diffusion): LD3 trainer.LD3Trainer with configs/cifar10.yml and utils.adjust_hyper (UniPC bh1 order 3, lambda
  time mode, rounds 2 + 5, 50 train / 50 valid pairs, batch 2), teacher UniPC-20 on the EDM grid as gen_data.py.
- gs, gas (diffusion): GAS GSWrapper / GSWrapperLatent + GeneralizedSolver, configs/edm/<dataset>.yaml (cifar10 for
  32 px, ffhq / afhqv2 for 64 px, cifar10 values otherwise), teacher UniPC from the config's teacher_solver_config as
  generate.py, train_size 1400 (GAS 5000 except 32 px), Adam + EMA as training.py. GAS: R3GAN discriminator.
- amed (diffusion): diff-sampler/amed-solver-main training.training_loop with AMED_loss (AMED-Solver, heun teacher,
  M = 1, scale_dir 0.01, time_uniform rho 1, batch 128, 10 kimg, Adam 5e-3: launch.sh CIFAR-10), solvers_amed.amed_sampler.
- dss (flow): NeuralSolver NeuralSolverSampler + solver_training.TrajsTrainer against a 100-step EulerSampler, Lion
  lr 1e-2, batch 4, 12500 iterations (configs/trajscut_fm_flowdcn_b_lion_t100.yml: 10000 noises x 5 epochs).
- bezier (flow): BezierFlow trainer.BFTrainer, 'si' Bezier schedule (32 control points) on the 'rf' schedule, Euler
  student, configs/flowdcn_imagenet.yml (rounds 5, 50 train / 50 valid, batch 2), teacher SciPy RK45 (rtol = atol =
  1e-6) from t = eps to T, as the earlier FlowDCN port.

Image only: amed (U-Net bottleneck hook: EDM / EDM2 backbones) and gas (R3GAN discriminator on images or 4-channel
latents). dss and bezier need a backbone velocity (flow backbones).

Deviations from the official recipes (all forced by the backbone, or chosen by the earlier image ports):
- Non-RGB samples (toys, latents): L2 instead of LPIPS for LD3 and BezierFlow, GSWrapperLatent with loss_l1_latents for
  GS (as the official latent configs); sample decoding is the identity except BezierFlow on image backbones.
- Toys: resolution 1, channels 2 wherever the official code scales by image size (LD3's adjust_hyper).
- Training noise is drawn from a seeded generator instead of the official per-seed files; no FID / visualisation runs.
- DSS: fp32 instead of 16-mixed and a plain loop instead of Lightning (as the FlowDCN port); conditional-only evaluation.
  The default recipe (method_version "dss_adapter_v1") steps with the RAW time deltas of the vendored sampler; under Lion
  lr 1e-2 they drift off sum 1 (guided runs ended at t = 0.9), which broke the cfg-1.375 results. Opt-in LB_DSS_RECIPE=paper
  (method_version "dss_paper_v2") is the recipe of the historical official-trainer run (sit_xl2/grid/dss/scripts/dss_grid.py):
  dt = softmax(r) with r init 1 (sums to 1, the dt the trainer already uses to pick targets), TrajsReWeightTrainer (final
  Huber), 8 x batch 4 per Lion step, 1565 steps. Teacher: Euler-100 on the backbone's own (guided) velocity; defaults unchanged.
- GAS: plain loop (training.py's update without its logging / evaluation); LD3, BezierFlow: CUDA-only parameter
  placement made device-aware, plots and GIFs disabled; --steps caps the official iteration budget.
- Unconditional autoguided EDM2-S (edm2_uncond_autog; Directive J4), an EDM network on latents, which no official config covers: only the denoiser call
  is ours. GS / GAS: solver blocks (teacher UniPC-20 bh1 logSNR, t_eps) of configs/edm/ffhq.yaml, training block (L1 on latents, latent discriminator, batch 8,
  30,000 iterations) of configs/ldm. LD3: solver, time mode and teacher (UniPC-20 logSNR, scripts/gen_data.sh) of configs/ffhq.yml, training block (LPIPS on decoded
  images, batch 1, rounds 2 + 3, lr_time_2 1e-3) of configs/latent_diff_imn.yml. AMED: launch.sh A.3 ImageNet (batch 64). DSS: the flow code through the
  velocity (D - x) / (1 - t) of the denoiser. GITS: launch.sh A.2.
- The frozen toy (results/experiments/toy2d/base.py) used simplified re-implementations; they are only a sanity check.
"""
import contextlib
import functools
import importlib
import json
import math
import os
import pickle
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Callable

import torch
import torch.utils.checkpoint
import yaml

import backbones
try:
    from provenance import stamp
except ImportError:  # imported without src/ on sys.path: load the sibling file directly
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("provenance", __import__("pathlib").Path(__file__).with_name("provenance.py"))
    _prov = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prov)
    stamp = _prov.stamp
import shooting
import tableau
from backbones import Backbone

THIRD = backbones.THIRD_PARTY
DIFF = THIRD / "diff-sampler"
sys.path.append(str(THIRD / "pylib"))  # ml_collections, torch_ema, lion_pytorch (pure python, vendored)
BIG = 1e8  # read-off level of flow time 0
LABELLED = (backbones.Edm2, backbones.LatentFlow)


def labelled(backbone: Backbone) -> bool:
    """Class-conditional backbones; the unconditional EDM2 (a subclass of Edm2) is not one."""
    return isinstance(backbone, LABELLED) and not isinstance(backbone, backbones.Edm2Uncond)


_active = []


def official(repo: Path, *names: str) -> list[types.ModuleType]:
    """Import modules of one official repository under its own top-level names.

    The repositories reuse names (solvers, utils, src, torch_utils, training, ...): those of the previously loaded one
    are dropped from sys.modules, and this one stays first on sys.path while in use.
    """
    tops = {p.stem for p in repo.iterdir() if p.suffix == ".py" or p.is_dir()}
    for name in list(sys.modules):
        if name.split(".")[0] in tops:
            del sys.modules[name]
    for old in _active:
        sys.path.remove(old)
    _active[:] = [str(repo)]
    sys.path.insert(0, str(repo))
    for d in repo.iterdir():  # folders without __init__.py would merge with other "src" folders on sys.path
        if d.is_dir() and not (d / "__init__.py").exists():
            sys.modules[d.name] = types.ModuleType(d.name)
            sys.modules[d.name].__path__ = [str(d)]
    return [importlib.import_module(n) for n in names]


@contextlib.contextmanager
def one_process():
    """A world-size-1 process group for official code written for torch.distributed."""
    if torch.distributed.is_initialized():
        yield
        return
    with tempfile.TemporaryDirectory() as folder:
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo", init_method=f"file://{folder}/store", rank=0, world_size=1)
        try:
            yield
        finally:
            torch.distributed.destroy_process_group()


def level(v) -> torch.Tensor:
    """A noise level or time as the official codes pass it, reduced to a scalar when the batch shares it."""
    v = torch.as_tensor(v)
    flat = v.reshape(-1)
    return flat[0] if len(flat) == 1 or bool((flat == flat[0]).all()) else v


class Model:
    """A denoiser behind the official interfaces: model(x, sigma, class_labels) as an EDM network, velocity(x, t, labels).

    Labels may be one-hot or integer; unconditional models ignore them. sigma_min / sigma_max are the backbone's grid
    ends; native_range is the raw network's own range where it has one (EDM pickles, used by GAS's EDMModel).
    """

    def __init__(self, denoise: Callable, velocity: Callable | None, channels: int, resolution: int, sigma_min: float, sigma_max: float,
                 label_dim: int, unet=None, native_range: tuple[float, float] | None = None):
        self._denoise, self._velocity = denoise, velocity
        self.img_channels, self.img_resolution, self.label_dim = channels, resolution, label_dim
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        self.native_range = native_range or (sigma_min, sigma_max)
        if unet is not None:
            self.model = unet  # AMED hooks model.enc

    @classmethod
    def of(cls, backbone: Backbone) -> "Model":
        shape = sample_shape(backbone)
        net = getattr(backbone, "net", None)
        unet = net.model if isinstance(backbone, backbones.PixelEdm) else types.SimpleNamespace(enc=net.unet.enc) if isinstance(backbone, backbones.Edm2) else None
        if isinstance(backbone, backbones.Edm2Uncond):  # AMED reads '8x8_block3' of unconditional EDM U-Nets; EDM2's last 8 x 8 block is block 2. In float32.
            if not hasattr(backbone, "bottleneck"):
                backbone.bottleneck = torch.nn.Identity()

                def tap(module, args, out):
                    backbone.bottleneck(out.float())

                net.unet.enc["8x8_block2"].register_forward_hook(tap)
            unet = types.SimpleNamespace(enc={"8x8_block3": backbone.bottleneck})
        native = (float(net.sigma_min), float(net.sigma_max)) if isinstance(backbone, backbones.PixelEdm) else None

        def denoise(x, s, y):  # float32 in and out, as the EDM networks cast their input
            return backbone.denoise(x.float().reshape(len(x), *shape), s, y).reshape(x.shape)

        def velocity(x, t, y):
            return backbone.velocity(x.float().reshape(len(x), *shape), t, y).reshape(x.shape)

        def velocity_of_denoiser(x, t, y):
            """The rectified-flow velocity of a VE denoiser: x_t = t D + (1 - t) noise, sigma = (1 - t) / t, v = (D - x_t) / (1 - t). Above the
            model's sigma_max (t < 1 / 81: the first call, at t = 0) the network is asked at sigma_max on the same noise."""
            if float(t.detach() if torch.is_tensor(t) else t) * (1 + backbone.a0) <= 1:
                sigma, u = torch.tensor(backbone.a0, dtype=torch.float32, device=x.device), x / (1 - t) * backbone.a0
            else:  # differentiable in t: DSS learns its time steps through the network's level as well
                sigma, u = torch.as_tensor((1 - t) / t, dtype=torch.float32, device=x.device), x / t
            return (denoise(u, sigma, y) - x) / (1 - t)

        c, r = image_dims(shape)
        return cls(denoise, velocity if hasattr(backbone, "velocity") else velocity_of_denoiser if isinstance(backbone, backbones.Edm2Uncond) else None, c, r, backbone.a_end, backbone.a0,
                   1000 if labelled(backbone) else 0, unet, native)

    def labels(self, y):
        if not self.label_dim or y is None:
            return None
        return y.argmax(1) if y.dim() == 2 else y

    def __call__(self, x, sigma, class_labels=None, **kwargs):
        return self._denoise(x, level(sigma), self.labels(class_labels))

    def velocity(self, x, t, labels=None):
        assert self._velocity is not None, "this method needs a flow backbone (with a velocity)"
        return self._velocity(x, level(t), self.labels(labels))


class Tracer:
    """Stand-in network: records each evaluation point (a row over the noise and past outputs) and its level, answers
    with a new basis vector. Flow-time calls go through the VE relations u = x / t, sigma = (1 - t) / t. Room for
    2 nfe calls: some official samplers make calls whose outputs they never use (LD3's UniPC at the last state)."""

    def __init__(self, nfe: int, device: torch.device):
        n = 2 * nfe + 1
        self.basis = torch.eye(n, dtype=torch.float64, device=device).view(n, 1, n, 1, 1)
        self.points, self.levels = [], []

    def denoise(self, u, sigma, y=None):
        assert len(u) == 1 and level(sigma).dim() == 0, "the tracer needs one shared level"
        self.points.append(u.reshape(-1))
        self.levels.append(float(sigma))
        return self.basis[len(self.points)]

    def velocity(self, x, t, y=None):
        t = float(t) or 1 / (1 + BIG)
        return (self.denoise(x / t, (1 - t) / t) - x) / (1 - t)

    def model(self, label_dim: int) -> Model:
        n = self.basis.shape[2]
        return Model(self.denoise, self.velocity, n, 1, 0.002, 80.0, label_dim)


@functools.cache
def sample_shape(backbone: Backbone) -> tuple[int, ...]:
    return tuple(backbone.split("val")["noise"].shape[1:])


def image_dims(shape: tuple[int, ...]) -> tuple[int, int]:
    """(channels, resolution) of samples as the official codes see them."""
    return (shape[0], shape[1]) if len(shape) == 3 else (math.prod(shape), 1)


def as_images(x: torch.Tensor) -> torch.Tensor:
    return x if x.dim() == 4 else x.reshape(len(x), -1, 1, 1)


def draws(backbone: Backbone, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unit noise [n, C, H, W] and labels (None for unconditional backbones) from a seeded generator."""
    gen = torch.Generator().manual_seed(seed)
    noise = as_images(torch.randn(n, *sample_shape(backbone), generator=gen))
    labels = torch.randint(1000, (n,), generator=gen) if labelled(backbone) else None
    return noise.to(backbone.device), None if labels is None else labels.to(backbone.device)


class Official:
    """A learned baseline: fit() runs the official training, sample() the official sampler on a Model."""

    family, tableau = "diffusion", True
    earlier_seconds, fit_start = 0.0, 0.0

    def __init__(self, backbone: Backbone, nfe: int, workdir: Path):
        self.backbone, self.nfe, self.workdir, self.device = backbone, nfe, Path(workdir), torch.device(backbone.device)
        self.label_dim = 1000 if labelled(backbone) else 0
        self.channels, self.resolution = image_dims(sample_shape(backbone))
        self.workdir.mkdir(parents=True, exist_ok=True)

    def fit(self, model: Model, seed: int, steps: int | None) -> None:
        raise NotImplementedError

    def sample(self, model: Model, z: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        """Official sampler from unit noise z [B, C, H, W]; returns the samples."""
        raise NotImplementedError

    def state(self) -> dict:
        """The learned parameters, for the record."""
        raise NotImplementedError

    def dummy_labels(self, n: int) -> torch.Tensor:
        return torch.zeros(n, dtype=torch.long, device=self.device)


class GITS(Official):
    """GITS: official dynamic-programming schedule search, then the official iPNDM sampler on it."""

    def __init__(self, backbone, nfe, workdir):
        super().__init__(backbone, nfe, workdir)
        self.gits, self.solvers, self.utils = official(DIFF / "gits-main", "gits_utils", "solvers", "solver_utils")
        self.grid = dict(sigma_min=backbone.a_end, sigma_max=backbone.a0, schedule_type="polynomial", schedule_rho=7)

    def fit(self, model, seed, steps):
        torch.manual_seed(seed)
        with one_process():
            self.dp_list = self.gits.get_dp_list(model, self.device, dataset_name=self.backbone.name, num_warmup=256, max_batch_size=64, num_steps=self.nfe + 1,
                                                 num_steps_tea=61, solver="ipndm", solver_tea="ipndm", metric="dev", coeff=1.15, afs=False, max_order=4,
                                                 model_source="edm", denoise_to_zero=False, prompt=None, guidance_rate=None, **self.grid)

    def t_steps(self) -> torch.Tensor:
        return self.utils.get_schedule(61, device=self.device, dp_list=self.dp_list, **self.grid)

    def sample(self, model, z, y):
        t = self.t_steps()
        return self.solvers.ipndm_sampler(model, z, class_labels=y, num_steps=self.nfe + 1, afs=False, max_order=4, t_steps=t, **self.grid)

    def state(self):
        return dict(dp_list=[int(i) for i in self.dp_list], t_steps=self.t_steps().tolist())


class LD3(Official):
    """LD3: official two-grid time discretisation training of UniPC, and UniPC on the learned grids."""

    def __init__(self, backbone, nfe, workdir, sigma_range: tuple[float, float] | None = None, init_grid: str = "logsnr", teacher_edm: bool = False):
        super().__init__(backbone, nfe, workdir)
        self.latent = isinstance(backbone, backbones.Edm2Uncond)  # configs/latent_diff_imn.yml: LPIPS on decoded images, batch 1, rounds 2 + 3, lr_time_2 1e-3
        self.init_grid, self.teacher_edm = init_grid, teacher_edm  # opt-ins: "uniform_t" = grid uniform in flow time; teacher on the official EDM range 80 -> 0.002
        self.tr, self.ds, schedules, unipc = official(THIRD / "LD3", "trainer", "dataset", "noise_schedulers", "samplers.uni_pc")
        self.sigma_range = sigma_range or (backbone.a_end, backbone.a0)  # opt-in (sigma_min, sigma_max), e.g. the official EDM (0.002, 80)
        self.ns = schedules.NoiseScheduleVE(schedule="edm", sigma_min=self.sigma_range[0], sigma_max=self.sigma_range[1])
        self.unipc = unipc.UniPC
        self.teacher_ns = schedules.NoiseScheduleVE(schedule="edm", sigma_min=0.002, sigma_max=80.0) if teacher_edm else self.ns

    def init_logits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Timestep logits of the initial grid: ones / zeros = uniform logSNR (official); uniform_t = uniform in flow time t = 1 / (1 + sigma)
        over the grid's range, as our uniform-time baselines (softmax(p1) proportional to the lambda increments)."""
        p1, p2 = torch.ones(self.nfe + 1, device=self.device), torch.zeros(self.nfe + 1, device=self.device)
        if self.init_grid == "uniform_t":
            t = torch.linspace(1 / (1 + self.sigma_range[1]), 1 / (1 + self.sigma_range[0]), self.nfe + 1, dtype=torch.float64)
            lam = torch.log(t / (1 - t))
            d = lam[1:] - lam[:-1]
            p1 = torch.log(torch.cat([d.mean()[None], d])).float().to(self.device)
        return p1, p2

    def model_fn(self, model: Model, ns=None) -> Callable:
        """models/edm_uncond.model_wrapper (noise prediction in float64), passing the condition through."""
        ns = ns or self.ns

        def fn(x, t, cond=None, uncond=None):
            out = model(x, t, cond)
            return ((x - ns.marginal_alpha(t)[:, None, None, None] * out) / ns.marginal_std(t)[:, None, None, None]).to(torch.float64)
        return fn

    @torch.no_grad()
    def teacher(self, model, z, y):
        """gen_data.py: UniPC (bh1, order 3), 20 steps on the EDM grid."""
        ns = self.teacher_ns
        solver = self.unipc(ns, variant="bh1")
        t1, t2 = solver.prepare_timesteps(steps=20, t_start=ns.T, t_end=ns.eps, skip_type="logSNR" if self.latent else "edm", device=self.device)  # logSNR: scripts/gen_data.sh
        return solver.sample_simple(model_fn=self.model_fn(model, ns), x=ns.prior_transformation(z), timesteps=t1, timesteps2=t2, order=3, NFEs=20,
                                    condition=y, unconditional_condition=None).float()

    def fit(self, model, seed, steps):
        if steps == 0:  # untrained initial grid (uniform logSNR), no teacher needed
            ones, zeros = self.init_logits()
            self.t1, self.t2 = self.tr.discretize_model_wrapper(ones, zeros, self.ns.lambda_max, self.ns.lambda_min, self.ns, "lambda", 0.5)()
            return
        z, y = draws(self.backbone, 100, seed)
        ref = torch.cat([self.teacher(model, z[i:i + 20], None if y is None else y[i:i + 20]) for i in range(0, 100, 20)]) if self.latent else self.teacher(model, z, y)
        if self.latent:
            ref = self.decode(ref)
        items = [[z[i].cpu() for i in range(100)], [z[i].cpu() for i in range(100)], [ref[i].cpu() for i in range(100)],
                 [None if y is None else y[i].cpu() for i in range(100)], [None] * 100]
        train, valid = (self.ds.LD3Dataset(*(col[part] for col in items)) for part in (slice(0, 50), slice(50, 100)))
        n, c, r = self.nfe, self.channels, self.resolution
        rgb = c == 3 and r > 1
        cfg = self.tr.TrainingConfig(train_data=train, valid_data=valid, train_batch_size=1 if self.latent else 2, valid_batch_size=50 if self.latent else 150,
                                     lr_time_1=0.005, lr_time_2=round((0.001 if self.latent else 0.1) / n, 8),
                                     shift_lr=round(3.0 * 4 / n, 8), shift_lr_decay=0.5, min_lr_time_1=5e-5, min_lr_time_2=1e-6, win_rate=0.5, patient=5,
                                     lr2_patient=5, lr_time_decay=0.8, momentum_time_1=0.9, weight_decay_time_1=0.0, loss_type="LPIPS" if rgb or self.latent else "L2",
                                     visualize=False, no_v1=False)
        mc = self.tr.ModelConfig(net=self.model_fn(model), decoding_fn=self.decode if self.latent else lambda x: x, noise_schedule=self.ns, solver=self.unipc(self.ns, variant="bh1"),
                                 solver_name="uni_pc", order=3, steps=n, prior_bound=round(0.001 * r * r * c / n**2, 8), resolution=r, channels=c,
                                 time_mode="lambda", solver_extra_params={}, snapshot_path=str(self.workdir), device=self.device)
        torch.manual_seed(seed)  # the official mains seed everything
        self.tr.save_gif = lambda path: None
        trainer = capped(self.tr.LD3Trainer, steps)(mc, cfg)
        trainer.params1.data.copy_(self.init_logits()[0])
        with contextlib.suppress(StopTraining):
            trainer.train(2, 3 if self.latent else 5)
        best = torch.load(self.workdir / "best_v2.pt", map_location=self.device)["best_t_steps"]
        self.t1, self.t2 = best[: n + 1], best[n + 1:]

    def decode(self, x):
        """Images in [-1, 1] of latents, two at a time (each chunk recomputed in backward)."""
        return torch.cat([torch.utils.checkpoint.checkpoint(lambda c: self.backbone.images(c) * 2 - 1, c, use_reentrant=False) for c in x.float().split(2)])

    def sample(self, model, z, y):
        solver = self.unipc(self.ns, variant="bh1")
        return solver.sample_simple(model_fn=self.model_fn(model), x=self.ns.prior_transformation(z), timesteps=self.t1, timesteps2=self.t2, order=3,
                                    NFEs=self.nfe, condition=y, unconditional_condition=None)

    def state(self):
        return dict(timesteps=self.t1.tolist(), timesteps2=self.t2.tolist(), sigma_range=list(self.sigma_range), init_grid=self.init_grid, teacher_edm=self.teacher_edm)


class StopTraining(Exception):
    """Raised to end an official training loop at the iteration cap."""


@contextlib.contextmanager
def cuda_means(device: torch.device):
    """Make .cuda() of tensors and modules move to device (CPU runs of code that hard-codes .cuda())."""
    if device.type == "cuda":
        yield
        return
    module_cuda = torch.nn.Module.cuda
    torch.Tensor.cuda = lambda t, *args, **kwargs: t.to(device)
    torch.nn.Module.cuda = lambda m, *args, **kwargs: m.to(device)
    try:
        yield
    finally:
        del torch.Tensor.cuda
        torch.nn.Module.cuda = module_cuda


def capped(trainer_class: type, steps: int | None) -> type:
    """LD3 / BezierFlow trainer with device-aware parameter placement (the originals call .cuda()), no plots, and an
    optional cap on training iterations."""

    class Trainer(trainer_class):
        def _initialize_params(self):
            with cuda_means(self.device):
                return super()._initialize_params()

        def _load_checkpoint(self, *args, **kwargs):
            with cuda_means(self.device):
                return super()._load_checkpoint(*args, **kwargs)

        def _visual_times(self):
            pass

        def _visual_curves(self):
            pass

        def _examine_checkpoint(self, it):
            super()._examine_checkpoint(it)
            if steps is not None and self.cur_iter >= steps:
                raise StopTraining

    return Trainer


class GS(Official):
    """GS: official Generalized Solver (time steps, time shifts, multistep coefficients) trained by regression."""

    adversarial = False

    def __init__(self, backbone, nfe, workdir):
        super().__init__(backbone, nfe, workdir)
        self.rgb = self.channels == 3 and self.resolution > 1
        if self.adversarial and not (self.rgb or self.channels == 4):
            raise ValueError("GAS's R3GAN discriminator needs RGB images or 4-channel latents")
        self.wrappers, self.base, self.algs, self.disc = official(THIRD / "GAS", "src.gas.gs_wrapper", "src.gas.base_model", "src.gas.sampling_algs",
                                                                  "src.gas.adversarial_module.load_discriminator")
        from ml_collections import ConfigDict

        for op in ("bias_act", "upfirdn2d"):  # compute nodes have no nvcc: R3GAN uses the reference implementations
            importlib.import_module(f"torch_utils.ops.{op}")._init = lambda: False
        name = backbone.name if (THIRD / "GAS" / "configs" / "edm" / f"{backbone.name}.yaml").exists() else "ffhq" if self.rgb and self.resolution == 64 else "cifar10"
        self.config = ConfigDict(yaml.safe_load((THIRD / "GAS" / "configs" / "edm" / f"{name}.yaml").read_text()))
        if isinstance(backbone, backbones.Edm2Uncond):  # an EDM network on latents: solver blocks of configs/edm, training block of configs/ldm (ImageNet, LSUN: identical)
            self.config = ConfigDict(yaml.safe_load((THIRD / "GAS" / "configs" / "edm" / "ffhq.yaml").read_text()))
            latent = yaml.safe_load((THIRD / "GAS" / "configs" / "ldm" / "cin256-v2.yaml").read_text())
            self.config.training.update(latent["training"])
            self.config.dataset.batch_size = latent["dataset"]["batch_size"]
            self.config.student_solver_config.loss_config.update(latent["student_solver_config"]["loss_config"])
        loss = self.config.student_solver_config.loss_config
        loss.loss_type = "GAS" if self.adversarial else "GS"
        if not self.rgb:
            loss.loss_key, loss.disc_type = "loss_l1_latents", f"latent_{self.channels}"  # configs/ldm
        if loss.disc_type == "CIFAR10":
            self.disc.url_dict["CIFAR10"] = str(backbones.WEIGHTS / "r3gan" / "R3GAN-CIFAR10-network-snapshot-final.pkl")
        self.config.student_solver_config.steps = self.config.student_solver_config.order = nfe

    def edm_model(self, model: Model, t_eps: float):
        """GAS EDMModel (VP reparametrisation of an EDM network) around a Model; labels are passed when conditional."""
        from ml_collections import ConfigDict

        class Adapter(self.base.EDMModel):
            def __init__(self, config, net, device):
                self.net, self.labels = net, None
                super().__init__(config, device)

            def load_model(self, path):
                return self.net

            def set_condition(self, condition):
                self.labels = condition

            def forward(self, x, t, cond=None):
                args = (x / self.s(t), self.sigma(t), self.labels)
                if os.environ.get("LB_CHECKPOINT") == "1":  # opt-in: recompute the network in backward (large latent models at GAS's batch size)
                    return torch.utils.checkpoint.checkpoint(self.model, *args, use_reentrant=False)
                return self.model(*args)

        config = ConfigDict(dict(type="EDM", path=None, t_eps=t_eps, conditional=bool(self.label_dim), guidance_scale=None))
        return Adapter(config, Ranged(model), self.device)

    def fit(self, model, seed, steps):
        from torch_ema import ExponentialMovingAverage

        cfg = self.config
        n = 5000 if self.adversarial and not (self.rgb and self.resolution == 32) else 1400  # README: --train_size
        z, y = draws(self.backbone, n, seed)
        teacher = self.edm_model(model, cfg.teacher_solver_config.t_eps)
        resume = self.workdir / "state.pt"  # written every 2,000 steps on the latent model (runs of up to a day)
        state = torch.load(resume, map_location="cpu", weights_only=False) if resume.exists() else None
        with torch.no_grad():
            ref = state["ref"].to(self.device) if state else torch.cat([
                self.algs.uni_pc_sampler(teacher, zc, cfg.teacher_solver_config, condition=None if y is None else y[i:i + len(zc)])[1] for i, zc in zip(range(0, n, 250), z.split(250))])
        torch.manual_seed(seed)
        self.student = self.edm_model(model, cfg.student_solver_config.t_eps)
        self.gs = (self.wrappers.GSWrapper if self.rgb else self.wrappers.GSWrapperLatent)(self.student, cfg.student_solver_config).to(self.device).eval()
        opt = torch.optim.Adam(self.gs.parameters(), lr=cfg.training.lr)
        ema = ExponentialMovingAverage(self.gs.parameters(), decay=cfg.training.ema_decay)
        gen, step, total, skip = torch.Generator().manual_seed(seed), 0, steps or cfg.training.n_iters, 0
        if state:
            self.gs.load_state_dict(state["gs"])
            opt.load_state_dict(state["opt"])
            ema.load_state_dict(state["ema"])
            if self.adversarial:
                self.gs.adv_loss.Opt.load_state_dict(state["disc_opt"])
            step, skip, self.earlier_seconds = state["step"], state["step"] % (n // cfg.dataset.batch_size), state["seconds"]
            gen.set_state(state["gen"])
            print(f"resumed at step {step}", flush=True)
        start = time.time()
        while step < total:
            epoch = gen.get_state()
            for k, idx in enumerate(torch.randperm(n, generator=gen).split(cfg.dataset.batch_size)):
                if k < skip:
                    continue
                if len(idx) < cfg.dataset.batch_size or step == total:
                    break
                idx = idx.to(self.device)
                cond = None if y is None else y[idx]
                batch = (z[idx], ref[idx], None, None) if self.rgb else (z[idx], ref[idx], ref[idx], cond)
                loss = self.gs.forward(batch=batch, return_timesteps=True)["loss_total"].mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.gs.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                ema.update(self.gs.parameters())
                step += 1
                if step % 100 == 0:
                    print(f"step {step} loss {loss.item():.4g} {time.time() - start:.0f}s", flush=True)
                if step % 2000 == 0 and isinstance(self.backbone, backbones.Edm2Uncond):
                    saved = dict(step=step, seconds=self.earlier_seconds + time.time() - self.fit_start, gen=epoch, ref=ref.cpu(), gs=self.gs.state_dict(), opt=opt.state_dict(), ema=ema.state_dict())
                    torch.save(saved | (dict(disc_opt=self.gs.adv_loss.Opt.state_dict()) if self.adversarial else {}), f"{resume}.tmp")
                    os.replace(f"{resume}.tmp", resume)
            skip = 0
        ema.copy_to(self.gs.parameters())

    def sample(self, model, z, y):
        net, self.student.model.inner = self.student.model.inner, model
        try:
            if self.rgb:
                return self.gs.student_sampler_fn(z)[1]
            return self.gs.student_sampler_fn(z, condition=y)[0]
        finally:
            self.student.model.inner = net

    def state(self):
        return {k: v.tolist() for k, v in self.gs.named_parameters() if v.requires_grad}


class GAS(GS):
    """GAS: GS plus the official R3GAN adversarial loss (image backbones only)."""

    adversarial = True


class Ranged:
    """A Model reporting its raw network's own sigma range, as GAS's EDMModel reads it from the EDM pickle."""

    def __init__(self, model: Model):
        self.inner = model
        self.sigma_min, self.sigma_max = model.native_range
        self.img_resolution = model.img_resolution

    def __call__(self, *args, **kwargs):
        return self.inner(*args, **kwargs)


class CondOnly:
    """NeuralSolver's samplers batch [unconditional; conditional] inputs for guidance. Guidance is inside the backbone,
    so only the conditional half is evaluated and returned for both halves, which the guidance then leaves unchanged."""

    def __init__(self, model: Model):
        self.model = model

    def __call__(self, x, t, labels):
        b = len(x) // 2
        v = self.model.velocity(x[b:], t[b:], labels[b:])
        return torch.cat([v, v])


class Served(torch.nn.Module):
    """Stands in for DSS's teacher sampler: returns the trajectory already computed for the current noises."""

    def __init__(self, box):
        super().__init__()
        self.box, self.guidance = box, 1.0

    def forward(self, net, images, labels, return_x_trajectory=False):
        return self.box.trajectory


class DSS(Official):
    """DSS: official NeuralSolver search (raw time deltas and velocity coefficients) against Euler-100 trajectories.

    LB_DSS_RECIPE=paper (opt-in) switches to the paper parametrisation, see the module docstring."""

    family = "flow"
    null_class = 1000
    paper = os.environ.get("LB_DSS_RECIPE") == "paper"
    method_version = "dss_paper_v2" if paper else "dss_adapter_v1"

    def __init__(self, backbone, nfe, workdir):
        super().__init__(backbone, nfe, workdir)
        self.ns, self.euler, sched, guidance, self.training = official(
            THIRD / "NeuralSolver", "src.diffusion.flow_matching.neuralsolver", "src.diffusion.flow_matching.sampling",
            "src.diffusion.flow_matching.scheduling", "src.diffusion.base.guidance", "src.diffusion.solver_training")
        self.common = dict(scheduler=sched.LinearScheduler(), w_scheduler=sched.LinearScheduler(), null_class=self.null_class,
                           guidance_fn=guidance.simple_guidance_fn, guidance=1.375)
        cls = self.softmax_sampler() if self.paper else self.ns.NeuralSolverSampler
        self.source = cls(num_steps=nfe, step_fn=self.ns.ode_step_fn, **self.common).to(self.device)

    def softmax_sampler(self):
        """Paper parametrisation (Sec. 4): dt = softmax(r), r init 1, coefficients init 0; steps with the dt the trainer picks targets with."""
        ns = self.ns

        class SoftmaxSolverSampler(ns.NeuralSolverSampler):
            def _register_parameters(self, num_steps):
                self._raw_solver_coeffs = torch.nn.Parameter(torch.zeros(num_steps, num_steps))
                self._raw_timedeltas = torch.nn.Parameter(torch.ones(num_steps))

            def _impl_sampling(self, net, images, labels):
                labels = torch.cat([torch.full_like(labels, self.null_class), labels], dim=0)
                x, preds, trajs = images, [], [images]
                dts = torch.softmax(self._raw_timedeltas, dim=0).to(images.dtype)
                coeffs, n = self._raw_solver_coeffs.to(images.dtype), self.num_steps
                for i in range(n):
                    out = self.guidance_fn(net(torch.cat([x, x]), torch.zeros(1, device=x.device, dtype=x.dtype).repeat(2 * len(x)) + sum(dts[:i]), labels), self.guidance)
                    preds.append(out)
                    v, csum = torch.zeros_like(out), 0.0
                    for j in range(i):
                        if n <= 6 and i >= n - 2 and j != i - 1:
                            continue
                        v = v + coeffs[i, j] * preds[j]
                        csum = csum + coeffs[i, j]
                    x = x + (v + (1 - csum) * preds[-1]) * dts[i]
                    trajs.append(x)
                return trajs

        return SoftmaxSolverSampler

    def fit(self, model, seed, steps):
        from lion_pytorch import Lion

        target = self.euler.EulerSampler(num_steps=100, step_fn=self.euler.ode_step_fn, **self.common).to(self.device)
        if self.paper:
            return self.fit_paper(model, seed, steps, target)
        trainer = self.training.TrajsTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
        trainer.setup(target, self.source)
        opt = Lion(self.source.parameters(), lr=1e-2, weight_decay=0.0)
        net = CondOnly(model)
        for it in range(steps or 12500):
            z, y = draws(self.backbone, 4, seed * 100000 + it)
            loss = trainer([net], z, self.dummy_labels(4) if y is None else y)["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (it + 1) % 500 == 0:
                print(f"step {it + 1} loss {loss.item():.4g}", flush=True)

    def fit_paper(self, model, seed, steps, target):
        from lion_pytorch import Lion

        trainer = self.training.TrajsReWeightTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
        trainer.setup(target, self.source)
        opt = Lion(self.source.parameters(), lr=1e-2, weight_decay=0.0)
        net, accum, first, resume = CondOnly(model), 8, 0, self.workdir / "state.pt"
        shared = isinstance(self.backbone, backbones.Edm2Uncond)  # teacher run once on the 8 x 4 noises of a step, then served in fours: same gradient, faster
        if shared:
            teacher = types.SimpleNamespace(trajectory=None)
            trainer.target_sampler = Served(teacher)
            if resume.exists():
                state = torch.load(resume, weights_only=False)
                self.source.load_state_dict(state["source"])
                opt.load_state_dict(state["opt"])
                first, self.earlier_seconds = state["step"], state["seconds"]
        for it in range(first, steps or 1565):
            opt.zero_grad()
            tot, parts = 0.0, [draws(self.backbone, 4, seed * 100000 + it * accum + k) for k in range(accum)]
            if shared:
                with torch.no_grad():
                    z = torch.cat([p[0] for p in parts])
                    trajectory = target(net, z, self.dummy_labels(len(z)), return_x_trajectory=True)
            for k, (z, y) in enumerate(parts):
                if shared:
                    teacher.trajectory = [x[4 * k:4 * k + 4] for x in trajectory]
                loss = trainer([net], z, self.dummy_labels(4) if y is None else y)["loss"] / accum
                loss.backward()
                tot += loss.item()
            opt.step()
            if (it + 1) % 50 == 0:
                print(f"step {it + 1} loss {tot:.4g} dt {torch.softmax(self.source._raw_timedeltas, 0).tolist()} {time.time() - self.fit_start:.0f}s", flush=True)
            if shared and (it + 1) % 200 == 0:
                torch.save(dict(step=it + 1, seconds=self.earlier_seconds + time.time() - self.fit_start, source=self.source.state_dict(), opt=opt.state_dict()), resume)

    def sample(self, model, z, y):
        return self.source(CondOnly(model), z, self.dummy_labels(len(z)) if y is None else y)

    def state(self):
        out = dict(raw_timedeltas=self.source._raw_timedeltas.tolist(), raw_solver_coeffs=self.source._raw_solver_coeffs.tolist())
        if self.paper:
            out["timedeltas"] = torch.softmax(self.source._raw_timedeltas.detach(), 0).tolist()
        return out


class Bezier(Official):
    """BezierFlow: official Bezier schedule and time-grid training, Euler student in the learned schedule."""

    family = "flow"

    def __init__(self, backbone, nfe, workdir):
        super().__init__(backbone, nfe, workdir)
        self.tr, self.schedules, euler, self.solver_base, self.ds = official(THIRD / "BezierFlow", "trainer", "noise_schedulers", "samplers.euler",
                                                                           "samplers.general_solver", "dataset")
        self.orig = self.schedules.get_scheduler("rf")()
        self.new = self.schedules.get_scheduler("si")(p_order=32, orig_sched=self.orig).to(self.device)
        self.solver = euler.Euler(self.new, "v_prediction", "v")
        self.images = isinstance(backbone, backbones.ImageBackbone)

    def converter(self, model: Model) -> Callable:
        """The official interpolant converter around the backbone velocity, evaluated at the second (decoupled) time."""
        def model_fn(x, t1, t2, condition=None, unconditional_condition=None, *args, **kwargs):
            return model.velocity(x, t2, condition)
        return self.schedules.make_interpolant_converter(self.orig, self.new, model_fn, self.solver_base.ODESolver(self.orig, "v_prediction", "v"))

    @torch.no_grad()
    def teacher(self, model, z, y):
        """SciPy RK45 (rtol = atol = 1e-6) on the velocity from t = eps to T, as the FlowDCN port's gen_teacher."""
        from scipy import integrate

        def ode(t, flat):
            x = torch.from_numpy(flat).to(self.device, torch.float32).view(z.shape)
            return model.velocity(x, torch.tensor(float(t), device=self.device), y).double().cpu().reshape(-1).numpy()

        sol = integrate.solve_ivp(ode, (self.orig.eps, self.orig.T), z.double().cpu().reshape(-1).numpy(), method="RK45", rtol=1e-6, atol=1e-6)
        return torch.from_numpy(sol.y[:, -1]).to(self.device, torch.float32).view(z.shape)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.images(x) * 2 - 1 if self.images else x

    def fit(self, model, seed, steps):
        z, y = draws(self.backbone, 100, seed)
        chunk = 10 if self.images else 100  # the FlowDCN port integrates 10 images at a time
        ref = self.decode(torch.cat([self.teacher(model, zc, None if y is None else y[i:i + chunk]) for i, zc in zip(range(0, 100, chunk), z.split(chunk))]))
        cols = [[z[i].cpu() for i in range(100)], [ref[i].cpu() for i in range(100)], [None if y is None else y[i].cpu() for i in range(100)], [None] * 100]
        train, valid = (self.ds.BFDataset(*(col[part] for col in cols)) for part in (slice(0, 50), slice(50, 100)))
        tc = self.tr.TrainingConfig(train_data=train, valid_data=valid, train_batch_size=2, valid_batch_size=10, lr_time_1=0.005, lr_time_2=0.1,
                                    min_lr_time_1=5e-5, min_lr_time_2=1e-6, patient=5, lr_time_decay=0.8, momentum_time_1=0.9, weight_decay_time_1=0.0,
                                    loss_type="LPIPS" if self.images else "L2", visualize=False, init_from=None)
        mc = self.tr.ModelConfig(net=self.converter(model), decoding_fn=self.decode, original_schedule=self.orig, noise_schedule=self.new, solver=self.solver,
                                 solver_name="euler", order=3, steps=self.nfe, resolution=self.resolution, channels=self.channels, time_mode="time",
                                 solver_extra_params=dict(save_traj=False, use_last_step=False), snapshot_path=str(self.workdir), device=self.device)
        torch.manual_seed(seed)  # the official mains seed everything
        self.tr.save_gif = self.tr.save_gif_si = lambda *args, **kwargs: None
        with contextlib.suppress(StopTraining):
            capped(self.tr.BFTrainer, steps)(mc, tc).train(5)
        snap = torch.load(self.workdir / "best.pt", map_location=self.device)
        self.new.load_state_dict(snap["scheduler_params"])
        ts = snap["best_t_steps"]
        self.s1, self.s2 = ts[: self.nfe + 1], ts[self.nfe + 1:]

    def sample(self, model, z, y):
        return self.solver.sample_simple(self.converter(model), z, self.s1, self.s2, NFEs=self.nfe, condition=y, unconditional_condition=None)

    def state(self):
        return dict(timesteps=self.s1.tolist(), timesteps2=self.s2.tolist(), schedule={k: v.tolist() for k, v in self.new.state_dict().items()})


class AMED(Official):
    """AMED-Solver: official predictor of per-sample intermediate levels from U-Net features; no shared tableau."""

    tableau = False

    def __init__(self, backbone, nfe, workdir):
        super().__init__(backbone, nfe, workdir)
        if not isinstance(backbone, (backbones.PixelEdm, backbones.Edm2)):
            raise ValueError("AMED reads U-Net bottleneck features: EDM / EDM2 backbones only")
        self.loop, self.solvers, self.dnnlib, _, _ = official(DIFF / "amed-solver-main", "training.training_loop", "solvers_amed", "dnnlib",
                                                              "training.networks", "training.loss")
        self.batch = 64 if isinstance(backbone, backbones.Edm2Uncond) else 128  # launch.sh: ImageNet 64, CIFAR-10 128
        self.afs = nfe % 2 == 1  # odd NFE use the analytical first step, as the EDM2 port; NFE = 2 (num_steps - 1) - afs
        self.settings = dict(num_steps=(nfe + self.afs) // 2 + 1, afs=self.afs, schedule_type="time_uniform", schedule_rho=1)

    def fit(self, model, seed, steps):
        kimg = 10 if steps is None else steps * self.batch / 1000
        e = self.dnnlib.EasyDict
        self.loop.create_model = lambda *args, **kwargs: model
        with one_process():
            self.loop.training_loop(
                run_dir=str(self.workdir), seed=seed, batch_size=self.batch, total_kimg=kimg, kimg_per_tick=1, snapshot_ticks=kimg, state_dump_ticks=kimg,
                dataset_name=self.backbone.name, guidance_type=None, guidance_rate=0.0, device=self.device,
                AMED_kwargs=e(class_name="training.networks.AMED_predictor", sampler_stu="amed", sampler_tea="heun", M=1, guidance_type=None, guidance_rate=0.0,
                              dataset_name=self.backbone.name, scale_dir=0.01, scale_time=0, max_order=3, predict_x0=True, lower_order_final=True,
                              num_steps=self.settings["num_steps"], afs=self.afs, schedule_type="time_uniform", schedule_rho=1),
                loss_kwargs=e(class_name="training.loss.AMED_loss"),
                optimizer_kwargs=e(class_name="torch.optim.Adam", lr=5e-3, betas=[0.9, 0.999], eps=1e-8))
        self.predictor_path = sorted(self.workdir.glob("network-snapshot-*.pkl"))[-1]
        self.load(self.predictor_path)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.predictor = pickle.load(f)["model"].to(self.device)

    def sample(self, model, z, y):
        labels = None if y is None else torch.eye(1000, device=z.device)[y]
        return self.solvers.amed_sampler(model, z, class_labels=labels, sigma_min=self.backbone.a_end, sigma_max=self.backbone.a0,
                                         AMED_predictor=self.predictor, **self.settings)

    def state(self):
        return dict(predictor=str(self.predictor_path), **self.settings)


METHODS = dict(gits=GITS, ld3=LD3, amed=AMED, gs=GS, gas=GAS, dss=DSS, bezier=Bezier)


@torch.no_grad()
def read_off(method: Official) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(a [N+1], B [N+1, N], s [N]) of the official sampler with the learned parameters, in fp64."""
    net = Tracer(method.nfe, method.device)
    final = method.sample(net.model(method.label_dim), net.basis[0], method.dummy_labels(1) if method.label_dim else None)
    calls = len(net.points)
    rows = torch.stack(net.points + [method.backbone.state_row(final.reshape(-1).double())]).cpu()[:, : calls + 1]
    used = [k for k in range(calls) if rows[:, k + 1].any()]  # drop calls whose outputs nothing uses
    assert len(used) == method.nfe, f"{len(used)} used network calls, not {method.nfe}"
    rows = rows[used + [calls]][:, [0] + [k + 1 for k in used]]
    assert not rows[:-1, 1:].triu().any(), "a stage uses an output it has not computed"
    return rows[:, 0], rows[:, 1:], torch.tensor(net.levels, dtype=torch.float64)[used]


@torch.no_grad()
def equivalence(method: Official, model: Model, a, B, s, n: int = 64) -> dict[str, float]:
    """Official sampler vs rollout of the read-off tableau on the same n noises."""
    z, y = draws(method.backbone, n, seed=999)
    shape = sample_shape(method.backbone)
    official_x = torch.cat([method.sample(model, zc, None if y is None else y[i:i + 32]) for i, zc in zip(range(0, n, 32), z.split(32))]).float()
    ours = shooting.generate(method.backbone, *(v.float().to(z.device) for v in (a, B)), z.reshape(n, *shape), y, s=s.float().to(z.device))
    diff = official_x.reshape(n, -1).double() - ours.reshape(n, -1).double()
    return dict(rel_l2=float(diff.norm() / official_x.double().norm()), max_abs=float(diff.abs().max()), n=n)


@torch.no_grad()
def amed_raw_equivalence(method: AMED, model: Model, n: int = 64) -> dict[str, float]:
    """AMED through the Model adapter vs on the raw EDM network (pixel EDM only), on the same noises."""
    z, _ = draws(method.backbone, n, seed=999)
    ours = method.sample(model, z, None).double()
    raw = method.sample(method.backbone.net, z, None).double()
    return dict(rel_l2=float((ours - raw).norm() / raw.norm()), max_abs=float((ours - raw).abs().max()), n=n)


def train(backbone: Backbone, name: str, nfe: int, seed: int, steps: int | None, out: Path, options: dict | None = None) -> dict:
    """Train a baseline with its official code; return its control: (a, B, s) for tableau methods, else a pointer to
    the official sampler state. The summary records the learned parameters and the official-vs-read-off check."""
    method = METHODS[name](backbone, nfe, Path(out).with_suffix(".work"), **{k: v for k, v in (options or {}).items() if k in ("sigma_range", "init_grid", "teacher_edm")})
    model = Model.of(backbone)
    method.fit_start = time.time()
    method.fit(model, seed, steps)
    seconds = method.earlier_seconds + time.time() - method.fit_start
    control = dict(model=backbone.name, method=name, nfe=nfe, seed=seed, steps=steps, family=method.family, learned=method.state(), **{k: v for k, v in (options or {}).items() if k not in ("sigma_range", "init_grid", "teacher_edm")})
    control["timing"] = dict(train_gpu_seconds=round(seconds, 1), gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", note="official training including its teacher samples")
    if hasattr(method, "method_version"):
        control["method_version"] = method.method_version
    if not method.tableau:
        if isinstance(backbone, backbones.PixelEdm):
            control["raw_net_equivalence"] = amed_raw_equivalence(method, model)
        return control
    a, B, s = read_off(method)
    if isinstance(backbone, backbones.Edm2Uncond) and method.family == "flow":  # the start at t = 0: Model.velocity_of_denoiser asks the network at sigma_max
        a[0], s[0] = a[0].clamp(max=backbone.a0), s[0].clamp(max=backbone.a0)
    return dict(control, a=a, B=B, s=s, equivalence=equivalence(method, model, a, B, s))


def sampler(control: dict, backbone: Backbone) -> Callable:
    """fn(z, y) -> samples for a control without a tableau (AMED): the official sampler with the saved predictor."""
    method = METHODS[control["method"]](backbone, control["nfe"], Path(control["learned"]["predictor"]).parent)
    method.load(Path(control["learned"]["predictor"]))
    method.predictor_path = control["learned"]["predictor"]
    model, shape = Model.of(backbone), sample_shape(backbone)
    return lambda z, y: method.sample(model, as_images(z), y).reshape(len(z), *shape)


def save(path: Path, control: dict) -> None:
    """Control JSON: tableau.save's format (a, B, s and the summary), or the summary alone for AMED."""
    if "a" in control:
        tableau.save(path, **control)
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stamp(control), indent=1))
