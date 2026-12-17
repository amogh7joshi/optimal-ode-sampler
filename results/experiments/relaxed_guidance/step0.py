"""Directive G STEP 0: the relaxed sampler at its CFG-consistent point (E = 0) reproduces the S2 control it is built on.

For one free-endpoint S2 control: write its relaxed-init control (src/relaxed_guidance.py, E = 0), then sample the FID-10k
validation noise (backbone.val_inputs, seeds 9000000+, disjoint from calib / test) with both, each through scripts/evaluate.py's
own sampler() (the S2 one is the path that scored the S2 control), in the same process and the same batches. Reports the max
abs difference of the final samples (model space) and of the uint8 images over all 10k, and FID-10k of each (no FD-DINOv2).
python step0.py --model sit --control S2.json --relaxed-out R.json --out step0_X.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones  # noqa: E402
import relaxed_guidance  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--relaxed-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--batch", type=int, help="sample batch (default the backbone's)")
    args = ap.parse_args()
    start, backbone = time.time(), backbones.load(args.model)
    backbone.sample_batch = args.batch or backbone.sample_batch
    saved = json.loads(Path(args.control).read_text())
    point = relaxed_guidance.restore(saved, torch.float32, backbone.device)
    relaxed_guidance.save(args.relaxed_out, point, model=saved["model"], nfe=saved["nfe"], seed=saved["seed"], init=args.control,
                          init_method_version=relaxed_guidance.S2_METHOD_VERSION, steps=0, plain_name="relaxed guidance at its CFG-consistent point")
    s2, _ = sampler(backbone, args.control, None, None)
    rel, _ = sampler(backbone, args.relaxed_out, None, None)
    scorers = dict(s2=backbone.scorer(False), relaxed=backbone.scorer(False))
    diff, pix, nonzero = 0.0, 0, 0
    for index in torch.arange(args.count).split(backbone.sample_batch):
        z, y = backbone.val_inputs(index)
        a, b = s2(z, y), rel(z, y)
        diff = max(diff, float((a.double() - b.double()).abs().max()))
        nonzero += int((a != b).sum())
        pa, pb = backbone.outputs(a), backbone.outputs(b)
        pix = max(pix, int((pa.int() - pb.int()).abs().max()))
        scorers["s2"].update(pa)
        scorers["relaxed"].update(pb)
    res = {k: v.result() for k, v in scorers.items()}
    out = dict(model=args.model, control=args.control, relaxed_control=args.relaxed_out, count=args.count, noise="val: seeds 9000000+ (backbone.val_inputs)",
               max_abs_diff_samples=diff, n_elements_different=nonzero, max_abs_diff_pixels=pix, fid10k_s2=res["s2"]["fid"], fid10k_relaxed=res["relaxed"]["fid"],
               scores=res, exact=diff == 0.0, seconds=round(time.time() - start), method_version=relaxed_guidance.METHOD_VERSION,
               plain_name="relaxed guidance init reproduces S2", registry_row="none", definitions=__doc__)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(out), indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("scores", "definitions")}))
    if not out["exact"]:
        sys.exit(3)  # not bit-exact: dependents (afterok) do not start


if __name__ == "__main__":
    main()
