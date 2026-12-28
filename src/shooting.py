"""Single shooting: run the sampler forward, score its final samples, and backpropagate to the controls.

Terminal objectives (OBJECTIVES): mmd (default) = the backbone's cost (objective.py) against the teacher bank; mse = paired MSE
F.mse_loss(sample, ref) to the split's teacher sample 'ref' from the same noise and label (mean over elements), as the
historical final_ours/sit/termcost Bmse* runs (sit_xl2/final_ours/scripts/final_flow.py design, loss 'mse'). Either loss is
divided by its value on the whole val split at the start (Euler) controls (final_flow.py: on the first 128 val samples).
lpips = paired LPIPS-VGG (lpips package, as the official GS loss_lpips: images in [-1, 1] bilinearly resized to 224) to the same
teacher sample; lpips_mmd = lpips / (its start value) + mmd / (its start value), equal weight. Image backbones only.
features (mmd terms): the cost's feature network (objective.FEATURES; default dino), its bank = backbone.data / bank_<name>.pt.
energy = unbiased energy distance (objective.energy) on the same features against the same bank; feat_paired = paired squared
feature distance |phi(sample) - phi(ref)|^2 to the teacher sample of the same noise (mean over samples; the teacher features are
computed once, before the clock starts, and their time is reported as ref_feature_seconds).
log_mse = the BNS paired loss (Shaul et al. 2024, Eq. 13): mean over samples of log(mean over elements of (sample - ref)^2), i.e.
minus PSNR up to constants, to the teacher sample of the same noise; not divided by its start value (a log is scale free).
target (bank terms): reference (default) = the teacher bank; data = real ImageNet-train images, bank_data.pt / bank_<name>_data.pt
from scripts/make_data_bank.py.
Recipe: the training procedure around the objective (learning-rate scale and schedule, Adam beta2, clipping, EMA decay, bank size);
its defaults are the standard procedure. Batches above backbone.micro samples (latent models: 32) take the same gradient in two passes (batch_backward).
"""
import dataclasses
import math
import time

import torch
import torch.nn.functional as F

import control_spaces
import tableau
import backbones
from backbones import Backbone

LR_GRID, LR_WEIGHTS, EMA_DECAY = 0.05, 0.02, 0.95
LOG_EVERY = 25
WARMUP, CLIP_WINDOW, CLIP_AFTER = 0.05, 100, 20  # warm-up share of the steps; clipping: median of the last 100 norms, from step 20 on
BUDGET_STEPS, BUDGET_BATCH = 1500, 32  # the fixed training budget of every image-model run: 48,000 sampled images (Directive T, amended)
METHOD_VERSION = "T2"  # fixed budget BUDGET_STEPS x BUDGET_BATCH, no bf16 (backbones.speedup)
OBJECTIVES = ("mmd", "mse", "lpips", "lpips_mmd", "energy", "feat_paired", "log_mse")
TARGETS = ("reference", "data")


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Training procedure. lr_scale multiplies LR_GRID and LR_WEIGHTS; schedule: constant, or cosine = linear warm-up over WARMUP of the
    steps, then cosine decay to 0; clip: scale a gradient whose total norm exceeds the median of the run's previous CLIP_WINDOW norms
    down to that median; ema: decay of the returned running average; ema_extra: further decays tracked on the same trajectory and handed
    to on_average(decay, summary) with that average loaded; bank_size: None = bank.pt (2,000), else the first rows of the larger bank (load_bank);
    grad_floor: also report gradient_to_floor at the returned average."""
    lr_scale: float = 1.0
    schedule: str = "constant"
    beta2: float = 0.999
    clip: bool = False
    ema: float = EMA_DECAY
    ema_extra: tuple = ()
    bank_size: int | None = None
    grad_floor: bool = False
    tag: str = METHOD_VERSION

    def lr_factor(self, step: int, steps: int | None) -> float:
        """Multiplier of the base learning rates at 0-based step."""
        if self.schedule == "constant":
            return self.lr_scale
        warm = max(1, round(WARMUP * steps))
        ramp = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
        return self.lr_scale * ramp


RECIPE_V2 = Recipe(schedule="cosine", beta2=0.99, ema=0.99, bank_size=5000, tag="recipe_v2")  # Directive F: every paper run, every arm at 1x
RECIPE_V2_BATCH, RECIPE_V2_STEPS = 64, 750  # 48,000 draws from the seed's 1,000 calibration noises, as before


def generate(backbone: Backbone, a: torch.Tensor, B: torch.Tensor, z: torch.Tensor, y: torch.Tensor | None, grad: bool = False,
             s: torch.Tensor | None = None, afs: bool = False, theta: torch.Tensor | None = None, fresh=None) -> torch.Tensor:
    """Samples of the tableau (a, B), evaluated at levels s (default a), from unit noise z; afs: analytical first stage.
    theta: fresh-noise angles (tableau module doc), the noise drawn by fresh(z, N) (default tableau.fresh_noise: a function of z)."""
    xi = None if theta is None else (fresh or tableau.fresh_noise)(z, len(theta))
    return backbone.sample_from(tableau.rollout(lambda u, l: backbone.denoise(u, l, y), z, a, B, grad, s, afs, theta, xi), a[-1])


@torch.no_grad()
def cost(backbone: Backbone, objective, bank: torch.Tensor, a: torch.Tensor, B: torch.Tensor, data: dict) -> float:
    """MMD of a whole split, with the kernel sums in fp64."""
    return split_cost(backbone, objective, bank, lambda z, y: generate(backbone, a, B, z, y), data)


@torch.no_grad()
def split_cost(backbone: Backbone, objective, bank: torch.Tensor, sample, data: dict, stat=None) -> float:
    """MMD (or stat(features, bank), e.g. objective.energy) of a whole split for any sampler sample(z, y), sums in fp64."""
    noise = data["noise"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    x = torch.cat([sample(z, y) for z, y in zip(noise, labels)])
    return float((stat or objective.mmd)(objective.features(backbone, x).double(), bank.double()))


@torch.no_grad()
def split_feat_paired(backbone: Backbone, objective, sample, data: dict, ref_feats: torch.Tensor) -> float:
    """Paired squared feature distance of a whole split to the teacher features ref_feats (in split order): mean over samples, fp64."""
    noise = data["noise"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    x = objective.features(backbone, torch.cat([sample(z, y) for z, y in zip(noise, labels)])).double()
    return float((x - ref_feats.double()).square().sum(1).mean())


def bank_file(features: str = "dino", target: str = "reference") -> str:
    """bank.pt (dino, teacher) / bank_<features>.pt / bank_data.pt / bank_<features>_data.pt."""
    return "bank" + ("" if features == "dino" else f"_{features}") + ("_data" if target == "data" else "") + ".pt"


@torch.no_grad()
def split_mse(backbone: Backbone, sample, data: dict) -> float:
    """Paired MSE of a whole split for any sampler sample(z, y): mean over samples and elements of (sample - ref)^2, sums in fp64."""
    noise, refs = data["noise"].split(backbone.sample_batch), data["ref"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    total = sum(float((sample(z, y).double() - r.double()).square().sum()) for z, y, r in zip(noise, labels, refs))
    return total / data["ref"].numel()


def log_mse(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per-sample log of the mean squared error over elements [n] (the BNS loss before the mean over samples)."""
    return (x - ref).flatten(1).square().mean(1).log()


@torch.no_grad()
def split_log_mse(backbone: Backbone, sample, data: dict) -> float:
    """BNS loss of a whole split for any sampler sample(z, y): mean over samples of log MSE, in fp64."""
    noise, refs = data["noise"].split(backbone.sample_batch), data["ref"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    return sum(float(log_mse(sample(z, y).double(), r.double()).sum()) for z, y, r in zip(noise, labels, refs)) / len(data["ref"])


def learn(backbone: Backbone, nfe: int, seed: int, minutes: float | None = None, steps: int | None = None,
          objective: str = "mmd", afs: bool = False, features: str = "dino", checkpoint_steps: tuple = (),
          on_checkpoint=None, noise: float | None = None, recipe: Recipe = Recipe()) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Learn the controls of an nfe-step sampler from the Euler / DDIM start.

    Stops after a number of steps, or after a time limit (default: the backbone's). Returns the running average of the
    controls as (a, B) and a summary. objective: mmd, mse, lpips or lpips_mmd (module doc). afs: one more stage, the first
    analytical (tableau.afs_denoise), so nfe network calls on nfe + 1 steps of the same grid rule (DDIM init on grid(nfe + 1)).
    on_checkpoint(step, a, B): called at each step in checkpoint_steps with the running average.
    noise: learn fresh-noise angles theta (tableau module doc) from this initial value, at the weights' learning rate; training
    draws new noise every step (generator seeded by seed), validation uses tableau.fresh_noise. The summary carries theta.
    """
    assert noise is None or not (afs or checkpoint_steps), "noise: no afs, no checkpoints"
    controls = tableau.Tableau(*tableau.ddim(backbone.grid(nfe + afs)), device=backbone.device, noise=noise)
    groups = [dict(params=[controls.log_a], lr=LR_GRID), dict(params=[controls.free_B], lr=LR_WEIGHTS)]
    if noise is not None:
        groups.append(dict(params=[controls.theta], lr=LR_WEIGHTS))
        draws = torch.Generator(backbone.device).manual_seed(seed)
        train_noise = lambda z, n: list(torch.randn((n, *z.shape), generator=draws, device=z.device, dtype=z.dtype))  # noqa: E731
    hook = None if on_checkpoint is None else (lambda step: on_checkpoint(step, *(v.detach() for v in controls.build(torch.float64))))
    sample = lambda z, y, grad=False: generate(backbone, *controls.build(), z, y, grad, afs=afs, theta=controls.theta,  # noqa: E731
                                                fresh=train_noise if grad and noise is not None else None)
    progress = lambda: f"a_N {controls.log_a[-1].exp().item():.3g}" + ("" if noise is None else f" theta {[round(v, 3) for v in controls.theta.tolist()]}")  # noqa: E731
    summary = optimize(backbone, nfe, seed, groups, sample, progress, minutes, steps, objective, features, checkpoint_steps, hook,
                       recipe=recipe)
    if noise is not None:
        summary.update(noise_init=noise, theta=controls.theta.detach().tolist())
    return *(v.detach() for v in controls.build(torch.float64)), dict(summary, afs=afs) if afs else summary


def learn_space(backbone: Backbone, nfe: int, seed: int, space: str, minutes: float | None = None, steps: int | None = None,
                fixed_endpoint: bool = False, endpoint: float | None = None, objective: str = "mmd", features: str = "dino",
                target: str = "reference", checkpoint_steps: tuple = (), on_checkpoint=None, recipe: Recipe = Recipe(),
                on_average=None) -> tuple[control_spaces.Space, dict]:
    """learn() in one of the control spaces S1-S4 (control_spaces.py) from the same Euler / DDIM start, objective and
    optimizer settings. Returns the space point (running average of its free parameters) and a summary.
    fixed_endpoint (S1, S2): terminal level held fixed; S2 at endpoint (default backbone.a_end).
    on_checkpoint(step, point): called at each step in checkpoint_steps with the running average loaded in the point.
    on_average(decay, point, summary): called at the end for each decay of recipe.ema_extra with that average loaded in the point."""
    point = control_spaces.euler(space, backbone, nfe, fixed_endpoint, endpoint=endpoint)
    summary = optimize(backbone, nfe, seed, point.groups(LR_GRID, LR_WEIGHTS), lambda z, y, grad=False: point.generate(backbone, z, y, grad),
                       point.progress, minutes, steps, objective, features, checkpoint_steps,
                       None if on_checkpoint is None else (lambda step: on_checkpoint(step, point)), target=target, recipe=recipe,
                       on_average=None if on_average is None else (lambda decay, summary: on_average(decay, point, summary)))
    return point, summary


def split_lpips(backbone: Backbone, perceptual, sample, data: dict) -> float:
    """Paired LPIPS of a whole split for any sampler sample(z, y): mean over samples."""
    noise, refs = data["noise"].split(backbone.sample_batch), data["ref"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    with torch.no_grad():
        return sum(float(perceptual(backbone, sample(z, y), r).double().sum()) for z, y, r in zip(noise, labels, refs)) / len(data["ref"])


def optimize(backbone: Backbone, nfe: int, seed: int, groups: list[dict], sample, progress, minutes: float | None, steps: int | None,
             terminal: str = "mmd", features: str = "dino", checkpoint_steps: tuple = (), on_checkpoint=None,
             target: str = "reference", recipe: Recipe = Recipe(), on_average=None, project=None) -> dict:
    """Adam on the parameter groups through sample(z, y, grad); leaves the running average in the parameters.
    terminal: the objective (module doc); the summary carries objective=<terminal> for every objective but mmd, and
    features=<name> for a feature network other than dino. on_checkpoint(step): called at each step in checkpoint_steps with
    the running average loaded into the parameters (restored afterwards). recipe, on_average(decay, summary): see Recipe."""
    assert terminal in OBJECTIVES and target in TARGETS, (terminal, target)
    uses_mmd, uses_lpips = terminal in ("mmd", "lpips_mmd", "energy"), terminal in ("lpips", "lpips_mmd")
    assert uses_mmd or target == "reference", "target applies to bank objectives only"
    objective = backbone.cost() if features == "dino" else backbone.cost(features)
    assert recipe.bank_size is None or target == "reference", "bank_size: teacher bank only"
    assert recipe.schedule == "constant" or steps, "a schedule needs a step budget"
    micro = backbone.micro or backbone.train_batch
    assert backbone.train_batch <= micro or terminal in ("mmd", "mse", "log_mse"), "batches above backbone.micro: mmd, mse, log_mse"
    bank = load_bank(backbone, features, target, recipe.bank_size) if uses_mmd else None
    perceptual = objective_lpips() if uses_lpips else None
    data, val = backbone.split(f"calib_s{seed}"), backbone.split("val")
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.Adam(groups, betas=(0.9, recipe.beta2))
    base_lrs, norms = [g["lr"] for g in opt.param_groups], []
    ref_seconds, ref_feats, val_ref_feats = time.time(), None, None
    if terminal == "feat_paired":  # teacher features of the training and val splits, once, outside the training clock
        ref_feats, val_ref_feats = (objective.features(backbone, d["ref"].to(backbone.device)) for d in (data, val))
    ref_seconds = time.time() - ref_seconds
    values = dict(mmd=lambda: split_cost(backbone, objective, bank, sample, val), mse=lambda: split_mse(backbone, sample, val),
                  log_mse=lambda: split_log_mse(backbone, sample, val),
                  lpips=lambda: split_lpips(backbone, perceptual, sample, val),
                  energy=lambda: split_cost(backbone, objective, bank, sample, val, energy_stat()),
                  feat_paired=lambda: split_feat_paired(backbone, objective, sample, val, val_ref_feats))
    value = (lambda: (values["lpips"](), values["mmd"]())) if terminal == "lpips_mmd" else values[terminal]
    first = value()
    gen, averages, step = torch.Generator().manual_seed(seed), {d: None for d in (recipe.ema, *recipe.ema_extra)}, 0
    start, limit = time.time(), 60 * (minutes or backbone.train_minutes)
    clock = GpuClock()
    while step < steps if steps else time.time() - start < limit:
        clock.begin()
        idx = torch.randperm(len(data["noise"]), generator=gen)[:backbone.train_batch].to(backbone.device)
        label = None if data["label"] is None else data["label"][idx]
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * recipe.lr_factor(step, steps)
        opt.zero_grad(set_to_none=True)
        split = len(idx) > micro
        x = None if split else sample(data["noise"][idx], label, grad=True)
        if split and terminal != "mmd":
            loss = paired_backward(backbone, terminal, sample, data["noise"][idx], label, data["ref"][idx], abs(first))
        elif split:
            loss = batch_backward(backbone, objective, bank, sample, data["noise"][idx], label, abs(first))
        elif terminal == "mse":
            loss = F.mse_loss(x, data["ref"][idx]) / abs(first)
        elif terminal == "log_mse":
            loss = log_mse(x, data["ref"][idx]).mean()
        elif terminal == "mmd":
            loss = objective.mmd(objective.features(backbone, x, grad=True), bank) / abs(first)
        elif terminal == "energy":
            loss = energy_stat()(objective.features(backbone, x, grad=True), bank) / abs(first)
        elif terminal == "feat_paired":
            loss = (objective.features(backbone, x, grad=True) - ref_feats[idx]).square().sum(1).mean() / abs(first)
        elif terminal == "lpips":
            loss = perceptual(backbone, x, data["ref"][idx], grad=True).mean() / abs(first)
        else:
            loss = (perceptual(backbone, x, data["ref"][idx], grad=True).mean() / abs(first[0])
                    + objective.mmd(objective.features(backbone, x, grad=True), bank) / abs(first[1]))
        if not split:
            loss.backward()
        norms.append(clip_to_median(params, norms, recipe.clip))
        opt.step()
        if project is not None:  # bounded coordinates back into their set (query_placement)
            project()
        now = [p.detach().clone() for p in params]
        averages = {d: now if avg is None else [d * e + (1 - d) * p for e, p in zip(avg, now)] for d, avg in averages.items()}
        step += 1
        clock.end()
        if on_checkpoint is not None and step in checkpoint_steps:
            with torch.no_grad():
                load_params(params, averages[recipe.ema])
                on_checkpoint(step)
                load_params(params, now)
        if step % LOG_EVERY == 0:
            print(f"step {step} loss {loss.item():.4f} {progress()} {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start
    timing = clock.summary(seconds)
    procedure = dict(dataclasses.asdict(recipe), batch=backbone.train_batch, micro=micro if backbone.train_batch > micro else None)
    floor = lambda: dict(grad_floor=gradient_to_floor(backbone, objective, bank, sample, val, params)) if recipe.grad_floor else {}  # noqa: E731
    for d in recipe.ema_extra:  # same trajectory, another average
        load_params(params, averages[d])
        extra = dict(nfe=nfe, seed=seed, steps=step, val_cost_start=first, val_cost=value(), batch=backbone.train_batch, timing=timing,
                     speed=getattr(backbone, "speed", []), method_version=recipe.tag, recipe=dict(procedure, ema=d), **floor())
        on_average(d, extra)
    load_params(params, averages[recipe.ema])
    last = value()
    summary = dict(nfe=nfe, seed=seed, steps=step, val_cost_start=first, val_cost=last)
    if terminal == "lpips_mmd":  # val_cost = the training loss (each term over its start value); the parts are kept
        summary.update(val_cost_start=2.0, val_cost=last[0] / first[0] + last[1] / first[1], val_lpips_start=first[0], val_lpips=last[0],
                       val_mmd_start=first[1], val_mmd=last[1])
    if features != "dino":
        summary["features"] = features
    if target != "reference":
        summary["target"] = target
    if terminal == "feat_paired":
        summary["ref_feature_seconds"] = round(ref_seconds)
    summary.update(batch=backbone.train_batch, train_seconds=round(seconds), timing=timing,
                   speed=getattr(backbone, "speed", []), method_version=recipe.tag, recipe=procedure,
                   grad_norm=dict(median=float(torch.stack(norms).median()), p90=float(torch.stack(norms).quantile(0.9)), max=float(torch.stack(norms).max())), **floor())
    return summary if terminal == "mmd" else dict(summary, objective=terminal)


def load_bank(backbone: Backbone, features: str = "dino", target: str = "reference", size: int | None = None) -> torch.Tensor:
    """The stored feature bank; size: the first rows of bank5k.pt (EDM2) or bank10k.pt (SiT), whose first 2,000 are bank.pt; other features:
    of bank5k_<features>.pt, the same teacher images (results/experiments/feature_space/make_banks.py)."""
    if size is None:
        return torch.load(backbone.data / bank_file(features, target)).to(backbone.device)
    names = ("bank5k.pt", "bank10k.pt") if features == "dino" else (f"bank5k_{features}.pt",)
    bank = torch.load(next(p for p in (backbone.data / n for n in names) if p.exists()))
    assert size <= len(bank), (size, len(bank))
    return bank[:size].to(backbone.device)


@torch.no_grad()
def load_params(params: list, values: list) -> None:
    for p, v in zip(params, values):
        p.copy_(v)


def batch_backward(backbone: Backbone, objective, bank: torch.Tensor, sample, noise: torch.Tensor, label, scale: float) -> torch.Tensor:
    """MMD loss of one large batch and its exact gradient in the parameters: features without a graph, the costate of the whole batch,
    then one backward per backbone.micro samples. Costs one extra forward pass."""
    micro = backbone.micro
    noises, labels = noise.split(micro), [None] * len(noise) if label is None else label.split(micro)
    with torch.no_grad():
        f = torch.cat([objective.features(backbone, sample(z, y)) for z, y in zip(noises, labels)])
    f.requires_grad_()
    loss = objective.mmd(f, bank) / scale
    for z, y, g in zip(noises, labels, torch.autograd.grad(loss, f)[0].split(micro)):
        (objective.features(backbone, sample(z, y, grad=True), grad=True) * g).sum().backward()
    return loss.detach()


def paired_backward(backbone: Backbone, terminal: str, sample, noise: torch.Tensor, label, ref: torch.Tensor, scale: float) -> torch.Tensor:
    """mse (over scale, as optimize) or log_mse of one large batch and its exact gradient, backbone.micro samples at a time (both are means over
    samples, so no extra pass)."""
    micro, total = backbone.micro, 0.0
    labels = [None] * len(noise) if label is None else label.split(micro)
    for z, y, r in zip(noise.split(micro), labels, ref.split(micro)):
        x = sample(z, y, grad=True)
        loss = (F.mse_loss(x, r) / scale if terminal == "mse" else log_mse(x, r).mean()) * len(z) / len(noise)
        loss.backward()
        total = total + loss.detach()
    return total


@torch.no_grad()
def clip_to_median(params: list, norms: list, clip: bool) -> torch.Tensor:
    """Total gradient norm before clipping; clip: scale the gradients so it is at most the median of the last CLIP_WINDOW norms."""
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
    if clip and len(norms) >= CLIP_AFTER:
        limit = torch.stack(norms[-CLIP_WINDOW:]).median()
        if norm > limit:
            for g in grads:
                g.mul_(limit / norm)
    return norm


def gradient_to_floor(backbone: Backbone, objective, bank: torch.Tensor, sample, val: dict, params: list, parts: int = 8) -> dict:
    """MMD gradient on the val split (held-out noises) at the current parameters against its sampling floor (the former stopping rule,
    commit 6db06d2): the costate of the whole split's features, then one backward per chunk, summed into `parts` disjoint parts.
    norm = |mean of the part estimates|, floor = |sd over parts / sqrt(parts)| (the norm a pure sampling-noise gradient would have)."""
    n, part = len(val["noise"]), torch.zeros(parts, sum(p.numel() for p in params), dtype=torch.float64, device=backbone.device)
    size = backbone.micro or backbone.train_batch
    chunks = [(i, val["noise"][i:i + size], None if val["label"] is None else val["label"][i:i + size]) for i in range(0, n, size)]
    with torch.no_grad():
        f = torch.cat([objective.features(backbone, sample(z, y)) for _, z, y in chunks]).double()
    f.requires_grad_()
    costate = torch.autograd.grad(objective.mmd(f, bank.double()), f)[0]
    for i, z, y in chunks:
        total = (objective.features(backbone, sample(z, y, grad=True), grad=True).double() * costate[i:i + size]).sum()
        grads = torch.autograd.grad(total, params, allow_unused=True)
        part[i * parts // n] += torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).double() for g, p in zip(grads, params)])
    est = part * parts
    norm, floor = float(est.mean(0).norm()), float((est.std(0) / parts ** 0.5).norm())
    return dict(norm=norm, floor=floor, ratio=norm / floor)


def energy_stat():
    from objective import energy

    return energy


def objective_lpips():
    from objective import PairedLpips  # lpips is only imported when used

    return PairedLpips()


class GpuClock:
    """Training-only GPU time: CUDA events around each step, summed once at the end (no per-step synchronisation)."""

    def __init__(self):
        self.pairs, self.a = [], None

    def begin(self):
        if torch.cuda.is_available():
            self.a = torch.cuda.Event(enable_timing=True)
            self.a.record()

    def end(self):
        if self.a is not None:
            b = torch.cuda.Event(enable_timing=True)
            b.record()
            self.pairs.append((self.a, b))

    def summary(self, wall: float) -> dict:
        if not self.pairs:
            return dict(train_gpu_seconds=None, wall_seconds=round(wall, 1))
        torch.cuda.synchronize()
        gpu = sum(a.elapsed_time(b) for a, b in self.pairs) / 1000
        import subprocess
        try:
            shared = len([l for l in subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                                                     text=True, timeout=30).stdout.splitlines() if l.strip()])
        except Exception:
            shared = None
        return dict(train_gpu_seconds=round(gpu, 1), wall_seconds=round(wall, 1), gpu=torch.cuda.get_device_name(), processes_on_gpu=shared)
