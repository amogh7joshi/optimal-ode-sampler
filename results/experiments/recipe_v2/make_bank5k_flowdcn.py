"""FlowDCN teacher bank of 5,000 for recipe_v2: data/training/flowdcn/bank5k.pt.   python make_bank5k_flowdcn.py   (GPU)

Rows 0-1999 are copied from bank.pt; rows 2000-4999 are the next noises of the same set (make_pairs(2, 10000, balanced), label = index % 1000)
from the same teacher (dopri5, rtol = atol = 1e-5, batch 125, uint8 decode, DINOv2-B/14 [CLS ; mean patch]) through scripts/make_teacher_data.py.
Check: the first 125 rows are regenerated and compared with bank.pt; stops if the banks' recipes differ."""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import make_teacher_data as mtd  # noqa: E402
import backbones  # noqa: E402
from objective import Features, mmd2  # noqa: E402
from provenance import stamp  # noqa: E402

DATA = ROOT / "data/training/flowdcn"

if __name__ == "__main__":
    assert not (DATA / "bank5k.pt").exists(), "refusing to overwrite"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    start, bb, feat = time.time(), backbones.LatentFlow("flowdcn", guidance=1.375), Features()
    noise, y = mtd.make_pairs(2, 10000, balanced=True)
    rows = lambda i, j: mtd.bank_feats(feat, mtd.decode_uint8(bb, mtd.teacher(bb, noise[i:j], y[i:j], mtd.SOLVER["bank_batch"])[0]))  # noqa: E731
    old = torch.load(DATA / "bank.pt")
    redo = rows(0, 125)
    cosine = float(torch.nn.functional.cosine_similarity(redo, old[:125]).min())
    print("regenerated rows: max abs diff", float((redo - old[:125]).abs().max()), "min cosine", cosine, flush=True)
    assert cosine > 0.99, "bank.pt is not from this recipe"
    new = []
    for h in range(2000, 5000, 1000):
        new.append(rows(h, h + 1000))
        print(h + 1000, f"{time.time() - start:.0f}s", flush=True)
    new = torch.cat(new)
    assert new.shape == (3000, 1536) and bool(new.isfinite().all())
    value = float(mmd2(old.cuda().double(), new.cuda().double()))
    torch.save(torch.cat([old, new]), DATA / "bank5k.pt")
    (DATA / "bank5k.json").write_text(json.dumps(stamp(dict(script="results/experiments/recipe_v2/make_bank5k_flowdcn.py", teacher=mtd.SOLVER,
        rows="make_pairs(2, 10000, balanced)[:5000]; rows 0-1999 = bank.pt", regenerated_min_cosine=cosine, unbiased_mmd2_old_vs_new=value,
        seconds=round(time.time() - start))), indent=1))
    print("MMD^2 old vs new", value)
