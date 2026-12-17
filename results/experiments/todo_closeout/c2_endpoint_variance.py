"""C2. Endpoint = missing variance: does the free terminal noise a_N z supply exactly the variance the denoiser part lacks?

For each free-endpoint S2 control of the endpoint study (results/experiments/endpoint/controls/<model>_N<n>_s<seed>_A1.json for NFE <= 10,
<model>_N<n>_s<seed>_A1_st600.json (600-step reruns, as the endpoint tracker) for NFE 16-32,
SiT and EDM2, NFE 4..32, seeds 123-125), on the first n noises of the model's test split (teacher sample ref of the same noise):
  final tableau state u_N = a_N z + S,  S = sum_j B[N, j] D_j  (src/tableau.py), returned sample x = c u_N with c the model's
  sample_from scale: EDM2 c = 1; SiT c = 1 / (1 + a_N) (x = x_t at t_N). All quantities below are in the model's sample units
  (multiplied by c), per element: across-batch variance over the n samples, averaged over elements (fp64).
  missing = Var(ref) - Var(c S); endpoint = (c a_N)^2 (z has unit variance and enters linearly, so its variance is a_N^2);
  ratio = missing / endpoint; also Var(x), the cross term 2 c^2 a_N Cov(S, z), and Var(c a_N z) measured on the same z.
  se_missing: bootstrap (200 resamples of the n pairs) standard error of missing.
Networks as in the training path (TF32 as the backbone sets it). Writes c2_endpoint_variance.json next to this file.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
from provenance import stamp  # noqa: E402

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")  # results live in the main checkout
CONTROLS = MAIN / "results/experiments/endpoint/controls"
OUT = MAIN / "results/experiments/todo_closeout/c2_endpoint_variance.json"
NFES, SEEDS, N, BOOT = (4, 5, 6, 8, 10, 16, 24, 32), (123, 124, 125), 1000, 200


def across_var(x: torch.Tensor) -> torch.Tensor:
    """Across-batch variance per element (unbiased), averaged over elements."""
    return x.var(0, unbiased=True).mean()


@torch.no_grad()
def decompose(backbone, a: torch.Tensor, B: torch.Tensor, noise, label, ref, batch: int) -> dict:
    n = len(noise)
    S = torch.empty(noise.shape, dtype=torch.float64, device=noise.device)  # stats and bootstrap on the GPU (fp64)
    for i in range(0, n, batch):
        z, y = noise[i:i + batch], label[i:i + batch]
        outs = []
        for k in range(B.shape[1]):
            u = a[k].float() * z
            for j, d in enumerate(outs):
                u = u + B[k, j].float() * d
            outs.append(backbone.denoise(u, a[k].float(), y))
        s = sum(B[-1, j] * d.double() for j, d in enumerate(outs))
        S[i:i + batch] = s
    aN = float(a[-1])
    c = 1 / (1 + aN) if isinstance(backbone, backbones.LatentFlow) else 1.0
    z, r = noise.double(), ref.double()
    S = c * S
    x = S + c * aN * z
    flat = lambda v: v.flatten(1)  # noqa: E731
    S, z, r, x = flat(S), flat(z), flat(r), flat(x)

    def stats(idx):
        Si, zi, ri, xi = S[idx], z[idx], r[idx], x[idx]
        vr, vs = across_var(ri), across_var(Si)
        Sc, zc = Si - Si.mean(0), zi - zi.mean(0)
        cov = (Sc * zc).sum(0).div(len(idx) - 1).mean()
        return dict(var_ref=float(vr), var_S=float(vs), var_x=float(across_var(xi)), var_noise_term=float(across_var(c * aN * zi)),
                    cross_term=float(2 * c * aN * cov), missing=float(vr - vs))

    full = stats(torch.arange(n, device=S.device))
    g = torch.Generator().manual_seed(0)
    boot = [stats(torch.randint(n, (n,), generator=g).to(S.device))["missing"] for _ in range(BOOT)]
    se = float(torch.tensor(boot).std())
    end = (c * aN) ** 2
    return dict(full, a_N=aN, scale_c=c, endpoint=end, ratio=full["missing"] / end, se_missing=se, se_ratio=se / end,
                paired_mse=float((x - r).square().mean()))


def variant_of(nfe: int) -> str:
    """NFE 16-32: the endpoint study's 600-step reruns (*_A1_st600, the controls its tracker reports); NFE <= 10: wall-clock runs."""
    return "_st600" if nfe >= 16 else ""


def main():
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if r.get("variant", "") == variant_of(r["nfe"])]  # drop rows of superseded controls
    done = {(r["model"], r["nfe"], r["seed"]) for r in rows}
    for model in ("sit", "edm2"):
        backbone = None
        for nfe in NFES:
            for seed in SEEDS:
                path = CONTROLS / f"{model}_N{nfe}_s{seed}_A1{variant_of(nfe)}.json"
                if (model, nfe, seed) in done or not path.exists():
                    continue
                backbone = backbone or backbones.load(model)
                data = backbone.split("test")
                saved = json.loads(path.read_text())
                a, B, s = endpoint.control_tableau(saved, backbone.device)
                if not torch.isfinite(a).all() or not torch.isfinite(B).all():  # diverged in the endpoint study (its tracker excludes it)
                    print(f"skip {path.name}: diverged (non-finite control)", flush=True)
                    continue
                assert torch.allclose(s, a[:-1]), "grid-coupled S2 controls only"
                if not rows:  # once: the decomposition's samples equal the sampler's own (velocity_form) samples
                    import analysis
                    vf = analysis.detached(analysis.as_point(saved, backbone.device).velocity())
                    ref8 = analysis.samples(backbone, vf, data["noise"][:8], data["label"][:8]).double()
                    chk = decompose(backbone, a, B, data["noise"][:8], data["label"][:8], ref8.to(backbone.device), 8)
                    print("check paired_mse vs own samples (should be ~0):", chk["paired_mse"], flush=True)
                res = decompose(backbone, a, B, data["noise"][:N], data["label"][:N], data["ref"][:N], backbone.sample_batch)
                rows.append(dict(model=model, nfe=nfe, seed=seed, variant=variant_of(nfe), control=str(path.relative_to(MAIN)), n=N, **res))
                print(json.dumps({k: rows[-1][k] for k in ("model", "nfe", "seed", "a_N", "missing", "endpoint", "ratio", "se_ratio")}), flush=True)
                OUT.write_text(json.dumps(stamp(dict(rows=rows, plain_name="endpoint missing-variance check", registry_row="none",
                                                     definitions=__doc__)), indent=1))


if __name__ == "__main__":
    main()
