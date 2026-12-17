"""Score a learned control or a baseline solver on the evaluation set, in one pass on one GPU.

python scripts/evaluate.py --model sit --control CONTROL.json --out SCORES.json
python scripts/evaluate.py --model sit --solver unipc3 --nfe 4 --out SCORES.json
python scripts/evaluate.py --model edm2 --control CONTROL.json --noise val --count 10000 --out SCORES_val10k.json

--noise eval (default): the standard evaluation set (backbone.eval_inputs). --noise val: the paper's FID-10k validation noise
(backbone.val_inputs: EDM2 seeds 9000000 + i, SiT make_pairs(9000000, 10000, balanced)).
--guidance G: sample at guidance G instead of the model's own (cross-CFG transfer: a control trained on sit_cfg2.0 scored at
1.0, ...). The score JSON then also records guidance (evaluation) and train_guidance (that of the control's "model").

A relaxed-guidance control (src/relaxed_guidance.py) is sampled by its own velocity-form rollout; its method_version is copied
into the score JSON. A control without a tableau (AMED, from train_baseline.py) is sampled by its official sampler; a control of a space
(train.py --space) by the velocity_form rollout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import baselines
import control_spaces
import image_pack
import learned_baselines
import relaxed_guidance
import tableau
import velocity_form
from provenance import stamp
from shooting import generate


def sampler(backbone: backbones.Backbone, control: str | None, solver: str | None, nfe: int | None) -> tuple:
    """(fn(z, y) -> samples, nfe) of a control (a tableau, or an official sampler) or of a baseline solver."""
    if control and json.loads(Path(control).read_text()).get("space") == relaxed_guidance.NAME:
        point = relaxed_guidance.restore(json.loads(Path(control).read_text()), torch.float32, backbone.device)
        return (lambda z, y: point.generate(backbone, z, y)), point.n
    if control and "space" in (saved := json.loads(Path(control).read_text())):
        vf = control_spaces.load(control, backbone.device)[0]
        return (lambda z, y: velocity_form.generate(backbone, vf, z, y)), vf.n
    if control and "a" not in saved:
        return learned_baselines.sampler(saved, backbone), saved["nfe"]
    a, B, meta = tableau.load(control, backbone.device) if control else (*baselines.baseline(solver, nfe, backbone), {})
    afs = bool(meta.get("afs"))  # analytical first stage: one stage without a network call
    return (lambda z, y: generate(backbone, a, B, z, y, s=meta.get("s"), afs=afs)), B.shape[1] - afs


@torch.no_grad()
def main(model: str, control: str | None, solver: str | None, nfe: int | None, count: int, dino: bool, pack: str | None, out: str,
         noise: str = "eval", guidance: float | None = None) -> None:
    start, backbone = time.time(), backbones.load(model)
    if guidance is not None:
        assert hasattr(backbone, "guidance"), f"{model} has no guidance"
        backbone.guidance = guidance
    assert not pack or isinstance(backbone, backbones.ImageBackbone), "--pack is for image backbones"
    sample, nfe = sampler(backbone, control, solver, nfe)
    scorer, kept = backbone.scorer(dino), []
    assert noise == "eval" or count <= backbones.VAL_COUNT, f"the validation noise set has {backbones.VAL_COUNT} entries"
    inputs = backbone.eval_inputs if noise == "eval" else backbone.val_inputs
    for index in torch.arange(count).split(backbone.sample_batch):
        outputs = backbone.outputs(sample(*inputs(index)))
        scorer.update(outputs)
        if pack:
            kept.append(outputs.permute(0, 2, 3, 1).cpu())
    result = dict(model=model, nfe=nfe, control=control, solver=solver, **scorer.result(), seconds=round(time.time() - start))
    if control and (version := json.loads(Path(control).read_text()).get("method_version")):
        result["method_version"] = version
    if noise != "eval":
        result["noise"] = f"{noise}: seeds {backbones.VAL_SEED}+ (backbone.val_inputs)"
    if guidance is not None:
        trained = json.loads(Path(control).read_text()).get("model") if control else None
        result.update(guidance=backbone.guidance, train_guidance=backbones.nominal_guidance(trained), train_model=trained)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(stamp(result), indent=1))
    if pack:
        image_pack.pack(pack, torch.cat(kept).numpy(), result)
    print(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--control", help="control JSON written by train.py or train_baseline.py")
    what.add_argument("--solver", help="baseline name, see baselines.py (needs --nfe)")
    ap.add_argument("--nfe", type=int)
    ap.add_argument("--count", type=int, default=50000)
    ap.add_argument("--no-dino", dest="dino", action="store_false")
    ap.add_argument("--pack", help="also keep the images in this lossless zip")
    ap.add_argument("--noise", choices=("eval", "val"), default="eval", help="eval: the standard set; val: the FID-10k validation noise")
    ap.add_argument("--guidance", type=float, help="sample at this guidance (default: the model's own); recorded with the control's training guidance")
    ap.add_argument("--out", required=True, help="score JSON to write")
    main(**vars(ap.parse_args()))
