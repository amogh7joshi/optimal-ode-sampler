"""Directive J, J1: teacher bank and noise splits of the unconditional autoguided EDM2-S, data/training/edm2_uncond_autog/.

python results/experiments/uncond_autog/make_teacher.py     (GPU, ~15 min)
bank5k.pt: DINOv2-B/14 [CLS ; mean patch] features of 5,000 samples of the published 63-call sampler (backbone.published: edm_sampler of
generate_images.py, TF32 off), seeds 4000000-4004999; bank.pt = its first 2,000 rows (the held-out MMD's bank, as on the conditional model).
Splits (noise only: the MMD needs no paired teacher samples, ref = None), the seeds of data/training/edm2: calib 1000000-1000999 (the SAME pool
for training seeds 123-125, as there: the seed only changes the batches drawn), val 2000000-2000255, test 3000000-3000999.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
from objective import Features, mmd2  # noqa: E402
from provenance import stamp  # noqa: E402

START = 4000000
SPLITS = dict(calib_s123=(1000000, 1000), calib_s124=(1000000, 1000), calib_s125=(1000000, 1000), val=(2000000, 256), test=(3000000, 1000))


@torch.no_grad()
def main(out: Path, total: int, first: int, cap: int) -> None:
    assert not (out / "bank5k.pt").exists(), "refusing to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    begin, bb, feat = time.time(), backbones.load("edm2_uncond_autog"), Features()
    for name, (seed, n) in SPLITS.items():
        noise = torch.cat([bb.eval_inputs(i)[0].cpu() for i in torch.arange(seed, seed + min(n, cap)).split(250)])
        torch.save(dict(noise=noise, label=None, ref=None), out / f"{name}.pt")
    torch.backends.cuda.matmul.allow_tf32 = False  # as generate_images.py
    rows = []
    for index in torch.arange(START, START + total).split(bb.sample_batch):
        x = bb.published(bb.eval_inputs(index)[0])
        rows += [feat(bb.images(c)).cpu() for c in x.split(16)]
        if len(rows) % 40 == 0:
            print(f"{sum(map(len, rows))} / {total} {time.time() - begin:.0f}s", flush=True)
    bank = torch.cat(rows)
    assert bank.shape == (total, 1536) and bank.isfinite().all()
    torch.save(bank, out / "bank5k.pt")
    torch.save(bank[:first].clone(), out / "bank.pt")
    halves = float(mmd2(bank[:first].cuda().double(), bank[first:].cuda().double()))
    (out / "bank5k.json").write_text(json.dumps(stamp(dict(script="results/experiments/uncond_autog/make_teacher.py", preset=bb.preset, guidance=bb.guidance,
        teacher="generate_images.edm_sampler defaults: 32 Heun steps, 63 guided evaluations, fp16 networks, TF32 off", seeds=f"{START}-{START + total - 1}; bank.pt = rows 0-{first - 1}",
        splits={k: f"{s}-{s + min(n, cap) - 1}" for k, (s, n) in SPLITS.items()}, unbiased_mmd2_first_vs_rest=halves, seconds=round(time.time() - begin))), indent=1))
    print("MMD^2 first rows vs rest", halves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=backbones.DATA / "training/edm2_uncond_autog")
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--cap", type=int, default=10**9, help="largest split size (smoke tests)")
    a = ap.parse_args()
    main(a.out, a.total, a.first, a.cap)
