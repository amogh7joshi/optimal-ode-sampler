"""Measurements of one learned control on the held-out test split (src/analysis.py has the definitions).

python scripts/analyze_control.py --model sit_cfg2.0 --control results/experiments/NAME/N4_s123.json --out J.json
python scripts/analyze_control.py --model sit_cfg2.0 --control C.json --guidance 1.0 --out J.json   # at CFG 1.0 and its teacher data

Held-out MMD and paired MSE, ensemble gradient-cancellation ratio (MSE and MMD, own free coordinates), excluded-direction
sensitivities (S2 -> S3, S3 -> S4) per unit RMS change of the final samples, terminal sensitivity (S2: own log sigma_N
coordinate; fixed-endpoint controls also src/endpoint.py sensitivity), output variance and high-frequency energy vs the
teacher, and the control's (alpha, W, t) and (a, B). Networks fp32 with TF32 off.
--guidance G: the model family at guidance G (backbones.at_guidance: sit_cfg<G> and its teacher data); default the model's own.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis
from provenance import stamp
import backbones

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--control", required=True, help="control JSON (train.py, or a tableau control a, B)")
    ap.add_argument("--guidance", type=float, help="evaluate at this guidance with its teacher data (default: the model's own)")
    ap.add_argument("--n", type=int, default=1000, help="first n noises of the split")
    ap.add_argument("--n-fd", type=int, default=256, help="noises for the finite-difference RMS normalisers")
    ap.add_argument("--endpoint-n", type=int, default=256, help="noises of src/endpoint.py sensitivity (fixed-endpoint controls)")
    ap.add_argument("--chunk", type=int, help="samples per backward chunk (default the backbone's train_batch)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, help="result JSON to write")
    args = ap.parse_args()
    start, saved = time.time(), json.loads(Path(args.control).read_text())
    name = backbones.at_guidance(args.model, args.guidance)
    backbone = backbones.load(name)
    trained = saved.get("model")
    result = dict(model=name, control=args.control, train_model=trained, objective=saved.get("objective", saved.get("loss", "mmd")),
                  guidance=getattr(backbone, "guidance", None), train_guidance=backbones.nominal_guidance(trained),
                  **analysis.analyze(backbone, saved, args.n, args.n_fd, args.chunk, args.split, args.endpoint_n))
    result["total_seconds"] = round(time.time() - start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps({k: result[k] for k in ("model", "control", "guidance", "train_guidance", "space", "heldout", "total_seconds")}))
