"""Directive J1b: is the solver scoring of the unconditional table right? Everything runs from the frozen checkout that produced the table (a614d51).

python solver_check.py --code CHECKOUT accounting --out OUT.json --figure FIG.jpg      Checks 1 and 4 (GPU, 16 noises)
python solver_check.py --code CHECKOUT conditional --solver unipc3 --steps 4 --out SCORES.json    Check 3: conditional EDM2, 10k (evaluate.py on a small GPU)
python solver_check.py --code CHECKOUT heun --steps 8 --out SCORES.json                Check 2: the published sampler at fewer Heun steps, 50k
Accounting: for each solver and NFE, the calls and noise levels seen at both networks; every guided output against
D_guide + w (D_main - D_guide) formed from the two raw outputs, w read from the published preset; the scored sample against the solver's own
official loop run directly on the model (the table samples through the solver's coefficients); and the effect of one more denoise at sigma_min.
Figure: 4 x 4 grids of seeds 0-15 per solver at 4 and 6 calls, and of the published 63-call sampler. The solver runs of Check 2 use evaluate.py as is.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SOLVERS = dict(euler="Euler", dpmpp3m="DPM-Solver++(3M)", unipc3="UniPC-3")
OFFICIAL = dict(euler=("euler_sampler", {}), dpmpp3m=("dpm_pp_sampler", dict(max_order=3, predict_x0=True, lower_order_final=True)),
                unipc3=("unipc_sampler", dict(max_order=3, predict_x0=True, lower_order_final=True, variant="bh2")))


def rel(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double(), b.double()
    return dict(max_abs=float((a - b).abs().max()), relative_rms=float((a - b).norm() / b.norm()))


@torch.no_grad()
def accounting(out: str, figure: str) -> None:
    import backbones
    import baselines
    import evaluate
    from provenance import stamp

    backbones.ImageBackbone.decode_chunk = 8  # memory only
    bb = backbones.load("edm2_uncond_autog")
    import generate_images as gi

    weight = gi.config_presets[bb.preset]["guidance"]
    z, y = bb.eval_inputs(torch.arange(16))
    seen = []  # (network, sigma, output)
    for key, net in (("main", bb.net), ("guide", bb.guide)):
        net.register_forward_hook(lambda _m, args, o, key=key: seen.append((key, float(args[1]), o.float())))
    result, grids = dict(weight=weight, schedule="rho 7, sigma_max 80, N + 1 levels down to sigma_min 0.002; N calls at the first N levels", cells={}), {}
    for n in (4, 6):
        for s, label in SOLVERS.items():
            guided, original = [], type(bb).denoise
            bb.denoise = lambda u, sigma, y=None: guided.append(original(bb, u, sigma, y)) or guided[-1]
            seen.clear()
            x = evaluate.sampler(bb, None, s, n)[0](z, y)
            calls = list(seen)
            del bb.denoise
            main, guide = ([c for c in calls if c[0] == k] for k in ("main", "guide"))
            mix = max(float((g + weight * (m - g) - d).abs().max()) for (_, _, m), (_, _, g), d in zip(main, guide, guided))
            name, options = OFFICIAL[s]
            import solver_utils
            import solvers

            def model(u, sigma, class_labels=None):
                return bb.denoise(u.float(), sigma.float() if torch.is_tensor(sigma) else torch.tensor(float(sigma), device="cuda"), None).to(u.dtype)

            model.sigma_min, model.sigma_max = 0.002, 80.0
            grid = solver_utils.get_schedule(n + 1, 0.002, 80.0, device="cuda", schedule_type="polynomial", schedule_rho=7).double()
            direct = getattr(solvers, name)(model, z.double(), class_labels=None, num_steps=n + 1, sigma_min=0.002, sigma_max=80.0, afs=False, t_steps=grid, **options)
            end = float(baselines.baseline(s, n, bb)[0][-1])
            result["cells"][f"{s}_{n}"] = dict(guided_calls=len(guided), main_calls=len(main), guide_calls=len(guide), levels=[c[1] for c in main], final_sigma=end,
                max_abs_guided_vs_formula=mix, official_loop_vs_scored=rel(direct, x), one_more_denoise_at_the_end=rel(bb.denoise(x, torch.tensor(end, device="cuda"), None), x))
            grids[f"{label}, {n} calls"] = bb.outputs(x).cpu()
            print(s, n, json.dumps(result["cells"][f"{s}_{n}"]), flush=True)
    seen.clear()
    torch.backends.cuda.matmul.allow_tf32 = False
    grids["Published sampler, 63 calls"] = bb.outputs(bb.published(z)).cpu()
    main = [c for c in seen if c[0] == "main"]
    result["published"] = dict(main_calls=len(main), guide_calls=len(seen) - len(main), first_level=main[0][1], last_level=main[-1][1], final_sigma=0.0)
    print(json.dumps(result["published"]))
    Path(out).write_text(json.dumps(stamp(result), indent=1))
    draw(grids, figure)


def draw(grids: dict, figure: str, tile: int = 120) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager

    font, side, gap, head = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 20), 4 * tile, 16, 32
    canvas = Image.new("RGB", (4 * side + 5 * gap, 2 * (side + head) + 3 * gap), "white")
    names = list(grids)
    place = {name: (i % 3, i // 3) for i, name in enumerate(names[:6])} | {names[6]: (3, 0)}
    for name, (c, r) in place.items():
        x0, y0 = gap + c * (side + gap), gap + r * (side + head + gap)
        ImageDraw.Draw(canvas).text((x0, y0 + 2), name, fill="black", font=font)
        for i, im in enumerate(grids[name]):
            canvas.paste(Image.fromarray(im.permute(1, 2, 0).numpy()).resize((tile, tile), Image.LANCZOS), (x0 + i % 4 * tile, y0 + head + i // 4 * tile))
    canvas.save(figure, quality=88)


def heun(steps: int, out: str) -> None:
    """evaluate.py --solver published with num_steps = steps; nothing else changes."""
    import backbones
    import evaluate

    def published(self, z):
        from generate_images import edm_sampler
        return edm_sampler(self.net, z, None, self.guide, guidance=self.guidance, num_steps=steps)

    backbones.Edm2Uncond.published = published
    original = evaluate.sampler
    evaluate.sampler = lambda *a: (original(*a)[0], 2 * steps - 1)
    evaluate.main("edm2_uncond_autog", None, "published", None, 50000, True, None, out)


def conditional(solver: str, nfe: int, out: str) -> None:
    """evaluate.py --model edm2 --solver S --nfe N --count 10000; the VAE decodes 8 images at a time to fit an L4."""
    import backbones
    import evaluate

    backbones.ImageBackbone.decode_chunk = 8
    evaluate.main("edm2", None, solver, nfe, 10000, True, None, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True)
    ap.add_argument("what", choices=("accounting", "conditional", "heun"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure")
    ap.add_argument("--steps", type=int, help="heun: Heun steps; conditional: calls")
    ap.add_argument("--solver")
    a = ap.parse_args()
    sys.path[:0] = [f"{a.code}/scripts", f"{a.code}/src"]
    if a.what == "accounting":
        accounting(a.out, a.figure)
    elif a.what == "conditional":
        conditional(a.solver, a.steps, a.out)
    else:
        heun(a.steps, a.out)
