"""CPU validation of src/residual_stat.py on the 2-D toys (features = the points): vectorised K, K_norm and the bootstrap vs
brute-force double loops; i == j exclusion; then scripts/residual_stat.py end to end. Run from the repo root:
python results/experiments/refree_cost/validate_toy.py
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones
import baselines
import residual_stat as rs
import shooting


def brute(x, d, xs, f):
    """Plain double loops in float64 numpy: {kernel: (K, K_norm, h)}."""
    x, d, xs, f = (np.asarray(v, np.float64).reshape(len(v), -1) for v in (x, d, xs, f))
    n, r = len(x), x - d
    out = {}
    for name in rs.KERNELS:
        feats = xs if name == "latent_gauss" else f
        if name == "dino_cubic":
            h, k = None, lambda i, j: (feats[i] @ feats[j] / feats.shape[1] + 1) ** 3
        else:
            dist = sorted(math.sqrt(((feats[i] - feats[j]) ** 2).sum()) for i in range(n) for j in range(i + 1, n))
            h = dist[(len(dist) - 1) // 2]  # lower median, as torch.median
            k = lambda i, j, h=h: math.exp(-((feats[i] - feats[j]) ** 2).sum() / (2 * h * h))
        s = ks = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    kij = k(i, j)
                    s += (r[i] @ r[j]) * kij
                    ks += kij
        K = s / (n * (n - 1))
        out[name] = (K, K / (np.mean((r * r).sum(1)) * ks / (n * (n - 1))), h)
    return out


def brute_bootstrap(m, idx):
    """U-statistic over position pairs (a, b) whose original indices idx[a] != idx[b]."""
    s = c = 0.0
    for a in range(len(idx)):
        for b in range(len(idx)):
            if idx[a] != idx[b]:
                s += m[idx[a], idx[b]]
                c += 1
    return s / c


def check(model: str, n: int = 40, sigma: float = 0.5) -> None:
    bb = backbones.load(model)
    z = torch.randn(n, 2, generator=torch.Generator().manual_seed(0))
    a, B = baselines.baseline("euler", 4, bb)
    x = shooting.generate(bb, a, B, z, None)
    xs = x + sigma * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    d = bb.denoise(xs, torch.tensor(sigma), None)
    f = d.flatten(1)
    terms, ref = rs.draw_terms(x, d, xs, f), brute(x, d, xs, f)
    for k in rs.KERNELS:
        t, (K, Kn, h) = terms[k], ref[k]
        print(f"{model} {k}: K {t['K']:.10e} brute {K:.10e} rel {abs(t['K'] - K) / abs(K):.1e} | K_norm {t['K_norm']:.6e} brute {Kn:.6e} "
              f"rel {abs(t['K_norm'] - Kn) / abs(Kn):.1e} | h {t['h']} brute {h}")
        assert abs(t["K"] - K) <= 1e-9 * abs(K) and abs(t["K_norm"] - Kn) <= 1e-9 * abs(Kn)
        assert h is None or abs(t["h"] - h) <= 1e-12 * h
        m = t["M"]
        assert float(m.diagonal().abs().max()) == 0.0, "diagonal not zeroed"
        r = (x.double() - d.double()).flatten(1)
        k_full = m.clone()
        with_diag = float((k_full + torch.diag((r * r).sum(1))).sum() / (n * (n - 1)))  # what including i == j (k_ii = 1) would give
        poisoned = rs.u_statistic(m + torch.diag(torch.full((n,), 1e6, dtype=torch.float64)))
        print(f"  i == j: u_statistic ignores a 1e6 diagonal ({float(poisoned):.10e}); including the diagonal would give {with_diag:.4e}")
        assert abs(float(poisoned) - t["K"]) <= 1e-12 * abs(t["K"])
        counts = rs.bootstrap_counts(n, 200, 7)
        reps = rs.bootstrap(m, counts)
        ident = rs.bootstrap(m, torch.ones(1, n, dtype=torch.float64))
        idx = torch.randint(n, (n,), generator=torch.Generator().manual_seed(3)).tolist()
        one = rs.bootstrap(m, torch.bincount(torch.tensor(idx), minlength=n).double()[None])
        bf = brute_bootstrap(m.numpy(), idx)
        lo, hi = rs.percentile_ci(reps)
        print(f"  bootstrap: identity resample {float(ident):.10e} (= K), one resample {float(one):.10e} brute {bf:.10e}, "
              f"200 resamples CI [{lo:.4e}, {hi:.4e}] std {float(reps.std()):.3e}")
        assert abs(float(ident) - t["K"]) <= 1e-12 * abs(t["K"]) and abs(float(one) - bf) <= 1e-9 * abs(bf)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float32)
    for model in ("toy_moons_diffusion", "toy_moons_flow"):
        check(model)
    with tempfile.TemporaryDirectory() as tmp:
        for model in ("toy_moons_diffusion", "toy_moons_flow"):
            subprocess.run([sys.executable, str(ROOT / "scripts" / "residual_stat.py"), "--model", model, "--n", "64", "--draws", "2",
                            "--sigmas", "0.1,1", "--resamples", "200", "--out", f"{tmp}/{model}"], check=True, cwd=ROOT)
            print(Path(f"{tmp}/{model}/rows.csv").read_text())
    print("ALL CHECKS PASSED")
