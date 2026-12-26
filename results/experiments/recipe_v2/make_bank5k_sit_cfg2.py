"""SiT teacher bank of 5,000 at CFG 2.0 for recipe_v2 (Directive F Stage 3): data/training/sit_cfg2.0/bank5k.pt. Rows 0-1999 = bank.pt; rows 2000-4999 are the next
noises of the same set from the same teacher (scripts/make_teacher_data.py). Check: the first 125 rows are regenerated and must match."""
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

DATA = ROOT / "data/training/sit_cfg2.0"

if __name__ == "__main__":
    assert not (DATA / "bank5k.pt").exists(), "refusing to overwrite"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    start, bb, feat = time.time(), backbones.LatentFlow("sit", guidance=2.0), Features()
    noise, y = mtd.make_pairs(2, 10000, balanced=True)
    rows = lambda i, j: mtd.bank_feats(feat, mtd.decode_uint8(bb, mtd.teacher(bb, noise[i:j], y[i:j], mtd.SOLVER["bank_batch"])[0]))  # noqa: E731
    old = torch.load(DATA / "bank.pt")
    cosine = float(torch.nn.functional.cosine_similarity(rows(0, 125), old[:125]).min())
    print("regenerated rows: min cosine", cosine, flush=True)
    assert cosine > 0.99, "bank.pt is not from this recipe"
    new = torch.cat([rows(h, h + 1000) for h in range(2000, 5000, 1000)])
    assert new.shape == (3000, 1536) and bool(new.isfinite().all())
    value = float(mmd2(old.cuda().double(), new.cuda().double()))
    torch.save(torch.cat([old, new]), DATA / "bank5k.pt")
    (DATA / "bank5k.json").write_text(json.dumps(stamp(dict(script="results/experiments/recipe_v2/make_bank5k_sit_cfg2.py", teacher=mtd.SOLVER, guidance=2.0,
        rows="make_pairs(2, 10000, balanced)[:5000]; rows 0-1999 = bank.pt", regenerated_min_cosine=cosine, unbiased_mmd2_old_vs_new=value, seconds=round(time.time() - start))), indent=1))
    print("MMD^2 old vs new", value)
