"""First-order certificates of operator-valued relaxations of one learned scalar control (src/operator_relaxation.py has the
definitions), and optionally their held-out test along the predicted descent directions.

python scripts/operator_diagnostic.py --model sit_cfg1.375 --control C.json --out R.json
python scripts/operator_diagnostic.py --model sit_cfg1.375 --control C.json --validate scalar,channel_mix,conv3,ring_mix,circulant,dense --out R.json

Both objectives (paired latent MSE and the training MMD) on every control: the cross-evaluation of trajectory and distributional
adjoints on the same trajectories. --validate: directions estimated on --split[:n], tested on --validate-split (default the calib
split of another seed than the control's: noises the control never trained on).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import operator_relaxation as opr
from provenance import stamp

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=opr.FOLDS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--chunk", type=int, help="samples per backward chunk (default the backbone's train_batch)")
    ap.add_argument("--validate", default="", help="comma-separated families to test on held-out noises")
    ap.add_argument("--validate-split", help="default calib_s<seed> of the next seed after the control's (123 -> 124 -> 125 -> 123)")
    ap.add_argument("--validate-n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    start, saved = time.time(), json.loads(Path(a.control).read_text())
    backbone = backbones.load(a.model)
    families = [f for f in a.validate.split(",") if f]
    result, kept = opr.diagnose(backbone, saved, a.n, a.folds, a.chunk, a.split, keep=bool(families))
    result = dict(model=a.model, control=a.control, objective=saved.get("objective", saved.get("loss", "mmd")), seed=saved.get("seed"), **result)
    if families:
        seed = int(saved.get("seed", 123))
        vsplit = a.validate_split or f"calib_s{ {123: 124, 124: 125, 125: 123}.get(seed, 124) }"
        result["validation"] = opr.validate(backbone, kept, vsplit, a.validate_n, families)
    result["definitions"] = opr.__doc__
    result["total_seconds"] = round(time.time() - start)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps({k: result[k] for k in ("model", "control", "space", "nfe", "heldout", "check_scalar_vs_coefficient_gradient_maxrel", "total_seconds")}))
