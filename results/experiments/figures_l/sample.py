"""Directive L, GPU part: images of figures L4-L6 from existing checkpoints (no training, no selection).

python results/experiments/figures_l/sample.py --part sit | edm2 | edm2_official
Writes <main checkout>/results/figures/L/samples/<model>_{grid,strip}_<nfe>_<method>.npy (uint8 NHWC) and <part>.json (classes, noise rule, files used).

Classes: np.random.default_rng(0).choice(1000, 8, replace=False). Noise i of class column c: CPU generator seed 1000 c + i. Grids (L4) use i = 0, strips (L5) the first
4 classes with i = 0..11, so every method, NFE and figure sees the same noises. Ours: seed 123 checkpoints. edm2_official: GITS and GAS through their official samplers
(edm2_img512/scripts), in a process of its own because that code brings its own copy of the EDM2 modules.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot import CLASSES, MAIN, NFES, OUT, STRIP_CLASSES, STRIP_NOISES, X, best_training_free

SAMPLES = OUT / "samples"
OURS = dict(s2="mmd_s2_freeendpoint", s4="mmd_s4", relaxed="mmd_relaxedguidance", afs="mmd_s2_afs")


def noise(shape: tuple, columns, index) -> tuple[torch.Tensor, torch.Tensor]:
    """(noise, label) for every column, then every index."""
    z = [torch.randn(shape, generator=torch.Generator().manual_seed(1000 * c + i)) for c in columns for i in index]
    return torch.stack(z).cuda(), torch.tensor([CLASSES[c] for c in columns for _ in index]).cuda()


def in_batches(fn, z, y, size: int = 8) -> np.ndarray:
    return torch.cat([fn(a, b).cpu() for a, b in zip(z.split(size), y.split(size))]).permute(0, 2, 3, 1).numpy()


def save(name: str, images: np.ndarray) -> None:
    np.save(SAMPLES / f"{name}.npy", images)
    print(name, images.shape, flush=True)


def control(model: str, nfe: int, method: str) -> Path:
    if method == "dss":
        return X / f"cfg_baselines/step1/controls/{model}_{nfe}steps_dss_official_seed0.json"
    return X / f"recipe_v2/controls/{model}_{nfe}steps_{OURS[method]}_seed123.json"


def ours(model: str) -> dict:
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    import backbones
    import evaluate

    backbone, used = backbones.load(model, fast=False), {}
    tf32 = torch.backends.cuda.matmul.allow_tf32
    shape = (4, 32, 32) if model == "sit" else (4, 64, 64)
    grid, strip = noise(shape, range(len(CLASSES)), [0]), noise(shape, range(STRIP_CLASSES), range(STRIP_NOISES))
    images = lambda sample: lambda z, y: backbone.outputs(sample(z, y))  # noqa: E731

    def run(nfe: int, method: str, solver: str | None = None) -> None:
        path = None if solver else control(model, nfe, method)
        sample = evaluate.sampler(backbone, path and str(path), solver, nfe)[0]
        used[f"{nfe}_{method}"] = solver or str(path.relative_to(MAIN))
        save(f"{model}_grid_{nfe}_{method}", in_batches(images(sample), *grid))
        if nfe == 4 and method in OURS:
            save(f"{model}_strip_4_{method}", in_batches(images(sample), *strip))

    for nfe in NFES:
        run(nfe, "euler", "ab1" if model == "sit" else "euler")  # ab1 = Euler on the uniform flow-time grid
        if model == "sit":
            run(nfe, "training_free", best_training_free(model, nfe)["method_key"])
            run(nfe, "dss")
        for method in OURS:
            run(nfe, method)
    if model == "sit":
        used["calls"] = first_steps(backbone, evaluate, grid)
    sample = evaluate.sampler(backbone, None, "reference", None)[0]  # turns TF32 off on EDM2, as its 50k scoring
    save(f"{model}_grid_reference", in_batches(images(sample), *grid))
    save(f"{model}_strip_reference", in_batches(images(sample), *strip))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return used


def first_steps(backbone, evaluate, grid) -> dict:
    """L6: the clean-image prediction D(x, sigma) and the level of every network call of S2 and S2 + AFS at 4 steps."""
    levels, denoise = {}, backbone.denoise
    z, y = (v[:STRIP_CLASSES] for v in grid)
    for method in ("s2", "afs"):
        calls = []

        def record(u, sigma, label):
            calls.append((float(sigma), denoise(u, sigma, label)))
            return calls[-1][1]

        backbone.denoise = record
        evaluate.sampler(backbone, str(control("sit", 4, method)), None, 4)[0](z, y)
        backbone.denoise = denoise
        assert len(calls) == 4, len(calls)
        levels[method] = [s for s, _ in calls]
        save(f"sit_calls_4_{method}", np.stack([in_batches(lambda v, _: backbone.outputs(v), d, y) for _, d in calls]))  # [call, class, H, W, 3]
    return levels


def edm2_official() -> dict:
    sys.path.insert(0, str(X / "edm2_img512/scripts"))
    import edm2_common as ec
    import gas_edm2
    import solvers_edm2 as se

    ctx, used = gas_edm2.oc.load_ctx(dino=False), {}
    net, guide, encoder, guidance = ctx["net"], ctx["gnet"], ctx["encoder"], ctx["w"]
    z, y = noise((4, 64, 64), range(len(CLASSES)), [0])
    onehot = torch.eye(net.label_dim, device="cuda")

    def run(nfe: int, method: str, hook, source: str) -> None:
        used[f"{nfe}_{method}"] = source
        save(f"edm2_grid_{nfe}_{method}", in_batches(lambda a, b: ec.decode(encoder, hook(net, a, onehot[b], guide, guidance, None)), z, y))

    for nfe in NFES:
        assert best_training_free("edm2", nfe)["method_key"] == "gits"
        run(nfe, "training_free", se.make_hook("gits_ipndm", nfe), "gits: results/experiments/edm2_img512/gits/dp.json")
    run(4, "gas", gas_edm2.student_hook(gas_edm2.load_student(ctx, "gas_A_N4")), "results/experiments/edm2_img512/gas/gas_A_N4.pt")
    return used


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("sit", "edm2", "edm2_official"), required=True)
    part = ap.parse_args().part
    SAMPLES.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        files = edm2_official() if part == "edm2_official" else ours(part)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from provenance import stamp

    calls = files.pop("calls", None)
    out = dict(classes=CLASSES, noise="CPU generator seed 1000 * column + index", files=files, **({"call_levels": calls} if calls else {}))
    (SAMPLES / f"{part}.json").write_text(json.dumps(stamp(out), indent=1))
