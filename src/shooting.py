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
"""
import time

import torch
import torch.nn.functional as F

import control_spaces
import tableau
from backbones import Backbone

LR_GRID, LR_WEIGHTS, EMA_DECAY = 0.05, 0.02, 0.95
FUSED_ADAM = True  # Directive T speedup (gate passed: results/experiments/speed)
LOG_EVERY = 25
METHOD_VERSION = "T1"  # Directive T: speed defaults (backbones.speedup) + fused Adam; with --stop-c: the convergence stopping rule
OBJECTIVES = ("mmd", "mse", "lpips", "lpips_mmd", "energy", "feat_paired", "log_mse")
TARGETS = ("reference", "data")


def generate(backbone: Backbone, a: torch.Tensor, B: torch.Tensor, z: torch.Tensor, y: torch.Tensor | None, grad: bool = False,
             s: torch.Tensor | None = None, afs: bool = False) -> torch.Tensor:
    """Samples of the tableau (a, B), evaluated at levels s (default a), from unit noise z; afs: analytical first stage."""
    return backbone.sample_from(tableau.rollout(lambda u, l: backbone.denoise(u, l, y), z, a, B, grad, s, afs), a[-1])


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
          on_checkpoint=None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Learn the controls of an nfe-step sampler from the Euler / DDIM start.

    Stops after a number of steps, or after a time limit (default: the backbone's). Returns the running average of the
    controls as (a, B) and a summary. objective: mmd, mse, lpips or lpips_mmd (module doc). afs: one more stage, the first
    analytical (tableau.afs_denoise), so nfe network calls on nfe + 1 steps of the same grid rule (DDIM init on grid(nfe + 1)).
    on_checkpoint(step, a, B): called at each step in checkpoint_steps with the running average.
    """
    controls = tableau.Tableau(*tableau.ddim(backbone.grid(nfe + afs)), device=backbone.device)
    groups = [dict(params=[controls.log_a], lr=LR_GRID), dict(params=[controls.free_B], lr=LR_WEIGHTS)]
    hook = None if on_checkpoint is None else (lambda step: on_checkpoint(step, *(v.detach() for v in controls.build(torch.float64))))
    summary = optimize(backbone, nfe, seed, groups, lambda z, y, grad=False: generate(backbone, *controls.build(), z, y, grad, afs=afs),
                       lambda: f"a_N {controls.log_a[-1].exp().item():.3g}", minutes, steps, objective, features, checkpoint_steps, hook)
    return *(v.detach() for v in controls.build(torch.float64)), dict(summary, afs=afs) if afs else summary


def learn_space(backbone: Backbone, nfe: int, seed: int, space: str, minutes: float | None = None, steps: int | None = None,
                fixed_endpoint: bool = False, endpoint: float | None = None, objective: str = "mmd", features: str = "dino",
                target: str = "reference", stop: "StopRule | None" = None, point=None) -> tuple[control_spaces.Space, dict]:
    """learn() in one of the control spaces S1-S4 (control_spaces.py) from the same Euler / DDIM start, objective and
    optimizer settings. Returns the space point (running average of its free parameters) and a summary.
    fixed_endpoint (S1, S2): terminal level held fixed; S2 at endpoint (default backbone.a_end)."""
    point = point or control_spaces.euler(space, backbone, nfe, fixed_endpoint, endpoint=endpoint)
    summary = optimize(backbone, nfe, seed, point.groups(LR_GRID, LR_WEIGHTS), lambda z, y, grad=False: point.generate(backbone, z, y, grad),
                       point.progress, minutes, steps, objective, features, target=target, stop=stop)
    return point, summary


def split_lpips(backbone: Backbone, perceptual, sample, data: dict) -> float:
    """Paired LPIPS of a whole split for any sampler sample(z, y): mean over samples."""
    noise, refs = data["noise"].split(backbone.sample_batch), data["ref"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    with torch.no_grad():
        return sum(float(perceptual(backbone, sample(z, y), r).double().sum()) for z, y, r in zip(noise, labels, refs)) / len(data["ref"])


def optimize(backbone: Backbone, nfe: int, seed: int, groups: list[dict], sample, progress, minutes: float | None, steps: int | None,
             terminal: str = "mmd", features: str = "dino", checkpoint_steps: tuple = (), on_checkpoint=None,
             target: str = "reference", stop: "StopRule | None" = None) -> dict:
    """Adam on the parameter groups through sample(z, y, grad); leaves the running average in the parameters.
    terminal: the objective (module doc); the summary carries objective=<terminal> for every objective but mmd, and
    features=<name> for a feature network other than dino. on_checkpoint(step): called at each step in checkpoint_steps with
    the running average loaded into the parameters (restored afterwards)."""
    assert terminal in OBJECTIVES and target in TARGETS, (terminal, target)
    uses_mmd, uses_lpips = terminal in ("mmd", "lpips_mmd", "energy"), terminal in ("lpips", "lpips_mmd")
    assert uses_mmd or target == "reference", "target applies to bank objectives only"
    objective = backbone.cost() if features == "dino" else backbone.cost(features)
    bank = torch.load(backbone.data / bank_file(features, target)).to(backbone.device) if uses_mmd else None
    perceptual = objective_lpips() if uses_lpips else None
    data, val = backbone.split(f"calib_s{seed}"), backbone.split("val")
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.Adam(groups, fused=FUSED_ADAM and backbone.device != "cpu")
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
    gen, average, step = torch.Generator().manual_seed(seed), None, 0
    start, limit = time.time(), 60 * (minutes or backbone.train_minutes)
    clock = GpuClock()
    if stop is not None:  # convergence rule: no wall-clock budget; steps is the safety cap
        stop.bind(backbone, terminal, objective, bank, sample, val, val_ref_feats, params)
    while (not stop.done(step)) if stop is not None else (step < steps if steps else time.time() - start < limit):
        clock.begin()
        idx = torch.randperm(len(data["noise"]), generator=gen)[:backbone.train_batch].to(backbone.device)
        label = None if data["label"] is None else data["label"][idx]
        x = sample(data["noise"][idx], label, grad=True)
        if terminal == "mse":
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
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        now = [p.detach().clone() for p in params]
        average = now if average is None else [EMA_DECAY * e + (1 - EMA_DECAY) * p for e, p in zip(average, now)]
        step += 1
        clock.end()
        if stop is not None and step % stop.every == 0:
            with torch.no_grad():
                now = [p.detach().clone() for p in params]
                for p, e in zip(params, average):
                    p.copy_(e)
            stop.check(step)  # at the running average (the reported iterate)
            with torch.no_grad():
                for p, e in zip(params, now):
                    p.copy_(e)
        if on_checkpoint is not None and step in checkpoint_steps:
            with torch.no_grad():
                now = [p.detach().clone() for p in params]
                for p, e in zip(params, average):
                    p.copy_(e)
                on_checkpoint(step)
                for p, e in zip(params, now):
                    p.copy_(e)
        if step % LOG_EVERY == 0:
            print(f"step {step} loss {loss.item():.4f} {progress()} {time.time() - start:.0f}s", flush=True)
    with torch.no_grad():
        for p, e in zip(params, average):
            p.copy_(e)
    seconds = time.time() - start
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
    summary.update(batch=backbone.train_batch, train_seconds=round(seconds), timing=clock.summary(seconds),
                   speed=getattr(backbone, "speed", []), method_version=METHOD_VERSION)
    if stop is not None:
        summary["timing"]["check_gpu_seconds"] = stop.gpu_seconds
        summary["stop"] = stop.summary(step)
    return summary if terminal == "mmd" else dict(summary, objective=terminal)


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


class StopRule:
    """Directive T stopping rule. Every `every` steps, at the running average: the gradient g of the training cost on the val
    split (held-out noises) in the optimiser's own coordinates, estimated on `parts` disjoint parts of the split (bank costs:
    the costate of the whole split's features, then each part's backward; paired costs: each part's mean). g = mean of the
    part estimates, floor = || sd over parts / sqrt(parts) || (the norm a pure sampling-noise gradient would have, as C1).
    Stop when ||g|| <= c * floor at `patience` consecutive checks, or at `cap` steps (then converged = False: NOT CONVERGED).
    record: further c values (larger, so earlier) whose first trigger step is logged and passed to on_trigger(c, step)
    (calibration runs save the running average there)."""

    def __init__(self, c: float = 1.0, every: int = 200, patience: int = 3, cap: int = 5000, parts: int = 8,
                 record: tuple = (), on_trigger=None):
        self.c, self.every, self.patience, self.cap, self.parts = c, every, patience, cap, parts
        self.levels = sorted({c, *record}, reverse=True)
        self.streak = {k: 0 for k in self.levels}
        self.triggered, self.history, self.on_trigger, self.gpu_seconds, self.stopped = {}, [], on_trigger, 0.0, False

    def bind(self, backbone, terminal, objective, bank, sample, val, val_ref_feats, params):
        assert terminal in ("mmd", "energy", "mse", "log_mse", "feat_paired"), f"stop rule: {terminal} not supported"
        self.backbone, self.terminal, self.objective, self.bank, self.sample = backbone, terminal, objective, bank, sample
        self.val, self.val_ref_feats, self.params = val, val_ref_feats, params

    def done(self, step: int) -> bool:
        return self.stopped or step >= self.cap

    def gradient(self):
        b, val, n = self.backbone, self.val, len(self.val["noise"])
        chunk = b.train_batch
        lab = lambda i: None if val["label"] is None else val["label"][i:i + chunk]  # noqa: E731
        if self.terminal in ("mmd", "energy"):
            stat = self.objective.mmd if self.terminal == "mmd" else energy_stat()
            with torch.no_grad():
                f = self.objective.features(b, torch.cat([self.sample(val["noise"][i:i + chunk], lab(i)) for i in range(0, n, chunk)])).double()
            f.requires_grad_()
            J = stat(f, self.bank.double())
            costate = torch.autograd.grad(J, f)[0]
        part = torch.zeros(self.parts, sum(p.numel() for p in self.params), dtype=torch.float64, device=b.device)
        for i in range(0, n, chunk):
            x = self.sample(val["noise"][i:i + chunk], lab(i), grad=True)
            if self.terminal in ("mmd", "energy"):
                tot = (self.objective.features(b, x, grad=True).double() * costate[i:i + chunk]).sum()
            elif self.terminal == "mse":
                tot = (x.double() - val["ref"][i:i + chunk].double()).flatten(1).square().mean(1).sum() / n
            elif self.terminal == "log_mse":
                tot = log_mse(x.double(), val["ref"][i:i + chunk].double()).sum() / n
            else:
                tot = (self.objective.features(b, x, grad=True).double() - self.val_ref_feats[i:i + chunk].double()).square().sum(1).sum() / n
            gs = torch.autograd.grad(tot, self.params, allow_unused=True)
            part[min(i * self.parts // n, self.parts - 1)] += torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).double()
                                                                          for g, p in zip(gs, self.params)])
        est = part * self.parts
        return est.mean(0), est.std(0) / self.parts ** 0.5

    def check(self, step: int) -> None:
        a = torch.cuda.Event(enable_timing=True)
        bev = torch.cuda.Event(enable_timing=True)
        a.record()
        g, se = self.gradient()
        bev.record()
        torch.cuda.synchronize()
        self.gpu_seconds += a.elapsed_time(bev) / 1000
        norm, floor = float(g.norm()), float(se.norm())
        self.history.append(dict(step=step, norm=norm, floor=floor, ratio=norm / floor if floor > 0 else float("inf")))
        for c in self.levels:
            self.streak[c] = self.streak[c] + 1 if norm <= c * floor else 0
            if self.streak[c] >= self.patience and c not in self.triggered:
                self.triggered[c] = step
                if self.on_trigger is not None and c != self.c:
                    self.on_trigger(c, step)
        if self.c in self.triggered:
            self.stopped = True
        print(f"check step {step} |g| {norm:.3g} floor {floor:.3g} ratio {norm / floor:.2f}", flush=True)

    def summary(self, step: int) -> dict:
        return dict(rule="|g| <= c * floor at `patience` consecutive checks (StopRule)", c=self.c, every=self.every, patience=self.patience,
                    cap=self.cap, parts=self.parts, steps=step, converged=self.c in self.triggered, status="converged" if self.c in self.triggered else "NOT CONVERGED",
                    triggered={str(k): v for k, v in self.triggered.items()}, history=self.history)
