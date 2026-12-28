"""CLIP and raw-latent teacher banks of the SAME 5,000 SiT teacher samples (CFG 1.375) as the DINOv2 bank of recipe_v2 (the first 5,000 rows of bank10k.pt).

python results/experiments/feature_space/make_banks.py      (GPU, ~30 min; Directive R part A)

Only the DINOv2 features of that bank were kept. Rows 0-1999: the latents saved in bank_source/latents.pt. Rows 2000-4999: solved again with the call of
hparam_tuning/make_bank10k.py (same noises, labels, dopri5, batch 125 in halves of 1,000). The DINOv2 features of all 5,000 decoded uint8 images must reproduce
bank10k.pt (max abs difference <= TOLERANCE), else nothing is written. Writes to data/training/sit:
  bank5k_clip.pt    [5000, 768]   CLIP ViT-L/14 image embedding of the uint8 images, as bank_clip.pt
  bank5k_latent.pt  [5000, 4096]  the flattened latents
  bank5k_features.json            the check and the generation time
"""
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
import objective  # noqa: E402
from provenance import stamp  # noqa: E402

DATA, SIZE, TOLERANCE = ROOT / "data/training/sit", 5000, 1e-3

if __name__ == "__main__":
    outs = [DATA / "bank5k_clip.pt", DATA / "bank5k_latent.pt"]
    assert not any(p.exists() for p in outs), "refusing to overwrite"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    bb = backbones.LatentFlow("sit", guidance=1.375)
    noise, y = mtd.make_pairs(2, 10000, balanced=True)
    source = torch.load(DATA / "bank_source/latents.pt")
    assert torch.equal(source["noise"], noise[:2000]) and torch.equal(source["label"], y[:2000])
    start, new = time.time(), []
    for h in range(2000, SIZE, 1000):
        new.append(mtd.teacher(bb, noise[h:h + 1000], y[h:h + 1000], mtd.SOLVER["bank_batch"])[0])
        print(f"{h + 1000} / {SIZE} {time.time() - start:.0f}s", flush=True)
    solve_seconds = time.time() - start
    latents = torch.cat([source["ref"].float(), *(z.float() for z in new)])
    images = mtd.decode_uint8(bb, latents)
    dino, stored = mtd.bank_feats(objective.Features(), images), torch.load(DATA / "bank10k.pt")[:SIZE]
    diff = (dino - stored).abs()
    check = dict(max_abs_rows_0_1999=float(diff[:2000].max()), max_abs_rows_2000_4999=float(diff[2000:].max()),
                 min_cosine=float(torch.nn.functional.cosine_similarity(dino, stored).min()))
    print("DINOv2 features against bank10k.pt[:5000]:", check, flush=True)
    assert max(check["max_abs_rows_0_1999"], check["max_abs_rows_2000_4999"]) <= TOLERANCE, "not the teacher images of the DINOv2 bank"
    clip = mtd.bank_feats(objective.ClipFeatures(), images)
    assert clip.shape == (SIZE, 768) and latents.shape == (SIZE, 4, 32, 32) and bool(clip.isfinite().all() and latents.isfinite().all())
    torch.save(clip, outs[0])
    torch.save(latents.flatten(1), outs[1])
    (DATA / "bank5k_features.json").write_text(json.dumps(stamp(dict(script="results/experiments/feature_space/make_banks.py", teacher=mtd.SOLVER, guidance=1.375,
        rows="make_pairs(2, 10000, balanced)[:5000], the images behind bank10k.pt[:5000]", dino_check=check, solved=SIZE - 2000, solve_seconds=round(solve_seconds),
        gpu=torch.cuda.get_device_name(), latent_rms=float(latents.square().mean().sqrt()))), indent=1))
    print("done", flush=True)
