"""EDM2 teacher bank of 5,000 for the combined recipe (Stage A picked M = 5,000): data/training/edm2/bank5k.pt.

python results/experiments/hparam_tuning/make_bank5k_edm2.py      (GPU, ~1.5 h)

Rows 0-1999 are copied from bank.pt (seeds 4000000-4001999); rows 2000-4999 are seeds 4002000-4004999 (noise and random class per seed) from the
same teacher through the same code (edm2_img512/scripts: Heun 64 steps, 127 NFE, guid-fid, fp32), float decode, DINOv2-B/14 [CLS ; mean patch].
The first 16 old seeds are regenerated as a check: their features must match bank.pt to 1e-2.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
DATA = ROOT / "data/training/edm2"
START, OLD, TOTAL, BATCH = 4000000, 2000, 5000, 64

if __name__ == "__main__":
    out = DATA / "bank5k.pt"
    assert not out.exists(), "refusing to overwrite"
    sys.path.insert(0, str(MAIN / "results/experiments/edm2_img512/scripts"))
    import oc_edm2 as oc  # the code behind bank.pt (sets its own paths)

    net, gnet, encoder, w = oc.ec.load_nets(oc.PRESET)
    begin, old = time.time(), torch.load(DATA / "bank.pt")

    @torch.no_grad()
    def latents(seeds):
        return torch.cat([oc.ec.sample(oc.gi.edm_sampler, net, gnet, seeds[i:i + BATCH], w, num_steps=oc.TEACHER_STEPS)[0].float().cpu()
                          for i in range(0, len(seeds), BATCH)])

    check, parts = latents(list(range(START, START + 16))), []
    for s in range(START + OLD, START + TOTAL, 1000):
        parts.append(latents(list(range(s, s + 1000))))
        print(f"{s + 1000 - START} / {TOTAL} {time.time() - begin:.0f}s", flush=True)
    del net, gnet, encoder
    torch.cuda.empty_cache()
    sys.path.insert(0, str(ROOT / "src"))
    import backbones
    from objective import Features, mmd2
    from provenance import stamp

    bb, feat = backbones.load("edm2"), Features()
    with torch.no_grad():
        feats = lambda z: torch.cat([feat(bb.images(c.cuda())) for c in z.split(16)]).cpu()  # noqa: E731
        diff = float((feats(check) - old[:16]).abs().max())
        print(f"regenerated seeds vs bank.pt: max abs diff {diff:.2e}", flush=True)
        assert diff < 1e-2, diff
        new = feats(torch.cat(parts))
    assert len(new) == TOTAL - OLD and new.isfinite().all()
    torch.save(torch.cat([old, new]), out)
    value = float(mmd2(old.cuda().double(), new.cuda().double()))
    (DATA / "bank5k.json").write_text(json.dumps(stamp(dict(script="results/experiments/hparam_tuning/make_bank5k_edm2.py", teacher=oc.TEACHER,
        seeds=f"{START}-{START + TOTAL - 1}; rows 0-1999 = bank.pt", regenerated_max_abs_diff=diff, unbiased_mmd2_old_vs_new=value,
        seconds=round(time.time() - begin))), indent=1))
    print("MMD^2 old vs new", value)
