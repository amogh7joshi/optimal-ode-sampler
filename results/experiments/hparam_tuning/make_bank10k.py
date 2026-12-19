"""Larger SiT teacher banks (CFG 1.375) for the reference-bank-size factor, and an independent held-out bank.

python results/experiments/hparam_tuning/make_bank10k.py      (GPU, ~1 h)

Same recipe as scripts/make_teacher_data.py bank (dopri5 rtol = atol = 1e-5, TF32, batch 125, uint8 VAE decode, DINOv2-B/14
[CLS ; mean patch], label = i % 1000). Writes to data/training/sit:
  bank10k.pt         [10000, 1536]: make_pairs(2, 10000, balanced=True); rows 0-1999 are copied from bank.pt, rows 2000-9999 are new.
                     A bank of size M is its first M rows (M / 1000 samples per class).
  bank_heldout.pt    [2000, 1536]: noise seed HELDOUT_SEED, used by no training run (validation only).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

import make_teacher_data as mtd  # noqa: E402  (adds the vendored torchdiffeq to the path)
import backbones  # noqa: E402
from objective import Features  # noqa: E402
from provenance import stamp  # noqa: E402

HELDOUT_SEED = 7001
DATA = ROOT / "data/training/sit"

if __name__ == "__main__":
    out = {"bank10k": DATA / "bank10k.pt", "heldout": DATA / "bank_heldout.pt"}
    assert not any(p.exists() for p in out.values()), "refusing to overwrite"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    start, bb = time.time(), backbones.LatentFlow("sit", guidance=1.375)
    feat = Features()

    def bank(noise, y):
        rows = []
        for h in range(0, len(noise), 1000):
            z, nfe = mtd.teacher(bb, noise[h:h + 1000], y[h:h + 1000], mtd.SOLVER["bank_batch"])
            rows.append(mtd.bank_feats(feat, mtd.decode_uint8(bb, z)))
            print(f"{h + 1000} / {len(noise)} nfe {sum(nfe) / len(nfe):.0f} {time.time() - start:.0f}s", flush=True)
        return torch.cat(rows)

    old = torch.load(DATA / "bank.pt")
    noise, y = mtd.make_pairs(2, 10000, balanced=True)
    source = torch.load(DATA / "bank_source/latents.pt")  # the noise behind bank.pt
    assert torch.equal(source["noise"], noise[:2000]) and torch.equal(source["label"], y[:2000])
    heldout = bank(*mtd.make_pairs(HELDOUT_SEED, 2000, balanced=True))
    torch.save(heldout, out["heldout"])
    big = torch.cat([old, bank(noise[2000:], y[2000:])])
    torch.save(big, out["bank10k"])
    from objective import mmd2

    check = {k: float(mmd2(a.cuda().double(), b.cuda().double())) for k, (a, b) in dict(
        old_vs_new8k=(old, big[2000:]), old_vs_heldout=(old, heldout), new8k_vs_heldout=(big[2000:], heldout)).items()}
    (DATA / "bank10k.json").write_text(json.dumps(stamp(dict(script="results/experiments/hparam_tuning/make_bank10k.py", teacher=mtd.SOLVER,
        bank10k="make_pairs(2, 10000, balanced); rows 0-1999 = bank.pt", heldout=f"make_pairs({HELDOUT_SEED}, 2000, balanced)",
        unbiased_mmd2=check, seconds=round(time.time() - start))), indent=1))
    print(check)
