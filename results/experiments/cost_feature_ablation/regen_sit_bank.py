"""Regenerate the 2000 SiT (CFG 1.375) teacher bank images, save them, and build every feature bank from the same saved images.

python results/experiments/cost_feature_ablation/regen_sit_bank.py      (GPU; run from the repo root)

The images behind data/training/sit/bank.pt were never saved. Same recipe as scripts/make_teacher_data.py bank (noise seed 2,
labels i % 1000, dopri5 rtol = atol = 1e-5, TF32 on, halves of 1000 at batch 125, uint8 VAE decode). Writes
data/training/sit/bank_source/{latents.pt, images.zip (lossless, src/image_pack.py), bank_dino.pt, meta.json} and
data/training/sit/bank_inception.pt, bank_clip.pt (features of the saved uint8 images). bank.pt is not touched; meta.json
records how the regenerated DINOv2 features compare with it (max abs diff, unbiased MMD^2 old vs new bank).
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
import image_pack  # noqa: E402
import objective  # noqa: E402

DATA = ROOT / "data/training/sit"
SRC = DATA / "bank_source"


@torch.no_grad()
def features(name: str, imgs: torch.Tensor) -> torch.Tensor:
    net = objective.FEATURES[name]()
    out = torch.cat([net(imgs[i:i + 100].cuda().float() / 255).cpu() for i in range(0, len(imgs), 100)])
    del net
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    outs = [SRC / "latents.pt", SRC / "images.zip", SRC / "bank_dino.pt", DATA / "bank_inception.pt", DATA / "bank_clip.pt"]
    if any(p.exists() for p in outs):
        sys.exit(f"refusing to overwrite: {[str(p) for p in outs if p.exists()]}")
    SRC.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    bb = backbones.LatentFlow("sit", guidance=1.375)
    noise, y = mtd.make_pairs(2, 10000, balanced=True)
    noise, y = noise[:2000], y[:2000]
    zs, nfe = [], []
    for h in range(0, 2000, mtd.SOLVER["bank_halves"]):
        z, n = mtd.teacher(bb, noise[h:h + 1000], y[h:h + 1000], mtd.SOLVER["bank_batch"])
        zs.append(z), nfe.extend(n)
    ref = torch.cat(zs)
    solve_seconds = time.time() - t0
    torch.save(dict(noise=noise, label=y, ref=ref), SRC / "latents.pt")
    imgs = mtd.decode_uint8(bb, ref)
    del bb
    torch.cuda.empty_cache()
    image_pack.pack(SRC / "images.zip", imgs.permute(0, 2, 3, 1).numpy(), dict(model="sit", guidance=1.375, what="teacher bank, i: label i % 1000",
                                                                               script="results/experiments/cost_feature_ablation/regen_sit_bank.py"))
    banks = {f: features(f, imgs) for f in ("dino", "inception", "clip")}
    torch.save(banks["dino"], SRC / "bank_dino.pt")
    torch.save(banks["inception"], DATA / "bank_inception.pt")
    torch.save(banks["clip"], DATA / "bank_clip.pt")
    old = torch.load(DATA / "bank.pt")
    d = (banks["dino"] - old).abs()
    cmp = dict(max_abs=float(d.max()), max_abs_cls_half=float(d[:, :768].max()), max_abs_patch_half=float(d[:, 768:].max()),
               mean_abs=float(d.mean()), mmd2_old_vs_new=float(objective.mmd2(old.double().cuda(), banks["dino"].double().cuda())),
               mmd2_old_first_vs_second_half=float(objective.mmd2(old[:1000].double().cuda(), old[1000:].double().cuda())))
    meta = dict(recipe="scripts/make_teacher_data.py bank (seed 2, labels i % 1000, dopri5 1e-5, TF32, halves 1000, batch 125, uint8 decode)",
                n=2000, nfe_per_batch=nfe, solve_seconds=round(solve_seconds), total_seconds=round(time.time() - t0),
                gpu=torch.cuda.get_device_name(), shapes={f: list(b.shape) for f, b in banks.items()}, dino_vs_bank_pt=cmp,
                files=[str(p.relative_to(ROOT)) for p in outs])
    (SRC / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
