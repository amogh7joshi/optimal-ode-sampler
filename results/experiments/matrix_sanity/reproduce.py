"""P1: our sampler with a classical solver's coefficients against the reference code of the main table, same noises, same guidance (evaluation only).

References: SiT = sit_xl2/bench/scripts/gen_arm.py (multistep, two_stage, dpmpp2m); EDM2 = the official diff-sampler solvers through
edm2_img512/scripts/solvers_edm2.py (ab2 / ab3 = ipndm_sampler with max_order 2 / 3).
Paths compared with the reference (final latents, before the VAE):
  matrix      : classical.rollout, the incremental matrix form with the hand-derived M (flow: starts at t = 0, ends at t = 1)
  code        : the trained path: control_spaces.S2FullHistory(log_a, free_B in fp32) -> velocity_form rollout, with the constants of training
                (SiT: a_0 = 1e4, i.e. start at t = 1e-4, a_N = 1e-5)
  code_limit  : flow only: the same code with a_0 = 1e8, a_N = 1e-8 (heun keeps a_N = 1e-5: its last call is at a_N, where the code reads the velocity
                back as (D - x) / (1 - t), so rounding is divided by 1 - t)
  floor       : the reference again from noise changed by one rounding error
Precision: strict = fp32, TF32 off, EDM2 without fp16; production = TF32 on, EDM2 fp16 (--floor-count noises).
  python results/experiments/matrix_sanity/reproduce.py --model sit --out DIR
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE, SRC = Path(__file__).resolve().parent, Path(__file__).resolve().parents[3] / "src"
MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
sys.path[:0] = [str(HERE), str(SRC)]
import backbones  # noqa: E402
import classical  # noqa: E402
import control_spaces  # noqa: E402
from provenance import stamp  # noqa: E402


def sit_reference(backbone):
    os.chdir(MAIN)  # gen_arm.py uses paths relative to results/experiments
    sys.path.insert(0, "sit_xl2/bench/scripts")
    import gen_arm

    def run(solver, n, z, y):
        spec = gen_arm.arm_spec(f"{solver}_N{n}")
        if isinstance(spec[0], str):
            return gen_arm.run_solver(backbone.net, z, y, *spec, backbone.guidance, True)
        return gen_arm.multistep(backbone.net, z, y, *spec, backbone.guidance, True)
    return run


def edm2_reference(backbone):
    sys.path.insert(0, str(MAIN / "edm2_img512/scripts"))
    import solvers_edm2 as se
    for order in (2, 3):
        se.ARMS[f"ab{order}_poly7"] = ("ipndm_sampler", "polynomial", dict(max_order=order), 1)

    def run(solver, n, z, y):
        arm = "heun_ds_poly7" if solver == "heun" else f"{solver}_poly7"
        labels = torch.nn.functional.one_hot(y, 1000).float()
        return se.make_hook(arm, n)(backbone.net, z, labels, backbone.guide, backbone.guidance, None)
    return run


def precision(backbone, strict: bool):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = not strict
    if isinstance(backbone, backbones.Edm2):
        for net in (backbone.net, backbone.guide):
            net.use_fp16 = not strict


def paths(backbone, flow: bool, solver: str, n: int) -> dict:
    kind = "flow" if flow else "ve"
    alpha, M, s = classical.matrix(solver, n, kind)
    if flow:
        velocity = lambda y: lambda x, t: backbone.velocity(x, torch.tensor(float(t), device=x.device), y)  # noqa: E731
        start = lambda z: z  # noqa: E731
    else:
        velocity = lambda y: lambda x, l: (x - backbone.denoise(x, torch.tensor(float(l), device=x.device), y)) / float(l)  # noqa: E731
        start = lambda z: float(s[0]) * z  # noqa: E731
    out = dict(matrix=lambda z, y: classical.rollout(velocity(y), start(z), alpha, M, s))
    for name, a0, a_end in (("code", backbone.a0, backbone.a_end),) + ((("code_limit", 1e8, backbone.a_end if solver == "heun" else 1e-8),) if flow else ()):
        L = classical.levels(solver, n, kind, 1 / (1 + a0), 1 / (1 + a_end))
        a, B = classical.to_denoiser_form(*classical.matrix(solver, n, kind, L)[1:], kind)
        point = control_spaces.S2FullHistory(a, B, torch.float32, "cuda")  # keeps log_a and B below the sub-diagonal; the rest follows from the row sums
        out[name] = lambda z, y, p=point: p.generate(backbone, z, y)
    return out


@torch.no_grad()
def main(model: str, count: int, floor_count: int, batch: int, nfes: list[int], solvers: list[str], out: str) -> None:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    backbone = backbones.load(model, fast=False)
    flow = isinstance(backbone, backbones.LatentFlow)
    reference, gpu, rows = (sit_reference if flow else edm2_reference)(backbone), torch.cuda.get_device_name(), []
    for n in nfes:
        for solver in solvers:
            t0, ours, acc, kept = time.time(), paths(backbone, flow, solver, n), {}, {}
            for index in torch.arange(count).split(batch):
                z, y = backbone.eval_inputs(index)
                z = z.float()
                for mode in ("strict", "production"):
                    if mode == "production" and index[0] >= floor_count:
                        continue
                    precision(backbone, mode == "strict")
                    ref = reference(solver, n, z, y).double()
                    todo = dict(ours)
                    if index[0] < floor_count:
                        eps = torch.randint(0, 2, z.shape, device=z.device, generator=torch.Generator(z.device).manual_seed(int(index[0]))) * 2 - 1
                        todo["floor"] = lambda z, y: reference(solver, n, z * (1 + eps * 2.0 ** -23), y)
                    for name, f in todo.items():
                        x = f(z, y).double()
                        d = (x - ref).abs()
                        m = acc.setdefault((mode, name), dict(max=0.0, sq=0.0, ref_sq=0.0, ref_max=0.0, numel=0, count=0))
                        m["max"], m["ref_max"] = max(m["max"], float(d.max())), max(m["ref_max"], float(ref.abs().max()))
                        m["sq"] += float(d.square().sum())
                        m["ref_sq"] += float(ref.square().sum())
                        m["numel"] += d.numel()
                        m["count"] += len(d)
                        if mode == "strict" and index[0] == 0:
                            kept[name] = x[:4].float().cpu().numpy()
                    if mode == "strict" and index[0] == 0:
                        kept["reference"] = ref[:4].float().cpu().numpy()
            for (mode, name), m in acc.items():
                rms, ref_rms = (m["sq"] / m["numel"]) ** 0.5, (m["ref_sq"] / m["numel"]) ** 0.5
                rows.append(dict(model=model, nfe=n, solver=solver, precision=mode, path=name, count=m["count"], max_abs=m["max"], rms=rms, ref_rms=ref_rms,
                                 rel_rms=rms / ref_rms, rel_max=m["max"] / m["ref_max"]))
                print(json.dumps(rows[-1]), flush=True)
            np.savez(out / f"latents_{model}_{solver}_{n}.npz", **kept)
            print(f"{model} {solver} {n}: {time.time() - t0:.0f}s", flush=True)
            (out / f"reproduction_{model}_{'_'.join(map(str, nfes))}.json").write_text(json.dumps(stamp(dict(rows=rows, guidance=backbone.guidance, gpu=gpu, noises=f"eval set 0..{count - 1}")), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("sit", "edm2"), required=True)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--floor-count", type=int, default=125)
    ap.add_argument("--batch", type=int, default=125)
    ap.add_argument("--nfes", type=int, nargs="+", default=[4, 6])
    ap.add_argument("--solvers", nargs="+", default=list(classical.SOLVERS))
    ap.add_argument("--out", required=True)
    main(**vars(ap.parse_args()))
