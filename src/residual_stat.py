"""Reference-free denoising-residual statistic (docs/cribs/DIRECTIVE_REFFREE_COST.md); no reference samples, no training.

For final sampler latents x_i (n of them) at a noise level sigma, one draw:
    x_s,i = x_i + sigma * eps_i                (VE frame of backbones.py; for flow backbones u = x_t / t, t = 1 / (1 + sigma))
    D_i   = backbone.denoise(x_s,i, sigma, y_i) (the guided denoiser the samplers call)
    r_i   = x_i - D_i                           (latent space, flattened, float64)
    K     = 1 / (n (n - 1)) sum_{i != j} <r_i, r_j> k(i, j)
    K_norm = K / (mean_i ||r_i||^2 * mean_{i != j} k(i, j))
Kernels (KERNELS): latent_gauss = exp(-d^2 / (2 h^2)) on the flattened x_s, h = the median of the n (n - 1) / 2 pairwise
Euclidean distances (torch.median: the lower median); dino_gauss = the same on the features of decode(D); dino_cubic =
objective.mmd2's kernel (f_i . f_j / dim + 1)^3 on those features. All pair algebra is float64; diagonal (i == j) terms are
zeroed before every sum.
Bootstrap (bootstrap()): resample the n sample indices with replacement (counts c, one fixed table for every set); the
replicate is the U-statistic over pairs of resampled positions whose ORIGINAL indices differ:
    K* = sum_{i != j} c_i c_j M_ij / (n^2 - sum_i c_i^2),   M_ij = <r_i, r_j> k(i, j) (draw-averaged by the caller).
"""
import torch

KERNELS = ("latent_gauss", "dino_gauss", "dino_cubic")


def off_diagonal(m: torch.Tensor) -> torch.Tensor:
    """m with its diagonal set to zero (a copy)."""
    m = m.clone()
    m.diagonal().zero_()
    return m


def squared_distances(x: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances of the rows of x [n, d] (float64), clamped at 0."""
    x = x.double()
    sq = (x * x).sum(1)
    return (sq[:, None] + sq[None, :] - 2 * x @ x.T).clamp_min(0)


def median_distance(d2: torch.Tensor) -> torch.Tensor:
    """Lower median of the pairwise distances i < j (torch.median) from the squared-distance matrix."""
    i, j = torch.triu_indices(len(d2), len(d2), 1, device=d2.device)
    return d2[i, j].sqrt().median()


def gaussian_kernel(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """exp(-d^2 / (2 h^2)) on the rows of x with the median-distance bandwidth h; returns (kernel [n, n] float64, h)."""
    d2 = squared_distances(x.flatten(1))
    h = median_distance(d2)
    return torch.exp(-d2 / (2 * h * h)), float(h)


def cubic_kernel(f: torch.Tensor) -> torch.Tensor:
    """objective.mmd2's kernel (f_i . f_j / dim + 1)^3, float64."""
    f = f.double()
    return (f @ f.T / f.shape[1] + 1) ** 3


def u_statistic(m: torch.Tensor) -> torch.Tensor:
    """1 / (n (n - 1)) sum_{i != j} m_ij (the diagonal is ignored whatever it holds)."""
    n = len(m)
    return off_diagonal(m).sum() / (n * (n - 1))


def kernels(xs: torch.Tensor, feats: torch.Tensor) -> dict[str, tuple[torch.Tensor, float | None]]:
    """The three kernels of one draw: {name: (k [n, n] float64, bandwidth or None)}."""
    return dict(latent_gauss=gaussian_kernel(xs), dino_gauss=gaussian_kernel(feats), dino_cubic=(cubic_kernel(feats), None))


def draw_terms(x: torch.Tensor, d: torch.Tensor, xs: torch.Tensor, feats: torch.Tensor) -> dict:
    """Per-pair terms and summaries of one draw. x, d, xs: [n, ...] latents; feats: [n, dim].
    Returns {kernel: dict(M = off-diagonal <r_i, r_j> k_ij [n, n] float64, K, K_norm, h, k_mean, r2_mean)}."""
    r = (x.double() - d.double()).flatten(1)
    gram = r @ r.T
    r2_mean = float((r * r).sum(1).mean())
    out = {}
    for name, (k, h) in kernels(xs, feats).items():
        m = off_diagonal(gram * k)
        K, k_mean = float(u_statistic(m)), float(u_statistic(k))
        out[name] = dict(M=m, K=K, K_norm=K / (r2_mean * k_mean), h=h, k_mean=k_mean, r2_mean=r2_mean)
    return out


def bootstrap_counts(n: int, resamples: int, seed: int, device="cpu") -> torch.Tensor:
    """[resamples, n] float64 multiplicities of the sample indices drawn with replacement (torch.randint, CPU generator seed)."""
    idx = torch.randint(n, (resamples, n), generator=torch.Generator().manual_seed(seed))
    counts = torch.zeros(resamples, n, dtype=torch.float64).scatter_add_(1, idx, torch.ones(resamples, n, dtype=torch.float64))
    return counts.to(device)


def bootstrap(m: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """U-statistic replicates over pairs of distinct ORIGINAL indices (module doc): [resamples] float64."""
    m = off_diagonal(m.double())
    c = counts.to(m.device, torch.float64)
    n = c.sum(1)
    return ((c @ m) * c).sum(1) / (n * n - (c * c).sum(1))


def percentile_ci(values: torch.Tensor, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the bootstrap replicates."""
    q = torch.tensor([(1 - level) / 2, (1 + level) / 2], dtype=torch.float64, device=values.device)
    lo, hi = torch.quantile(values.double(), q)
    return float(lo), float(hi)
