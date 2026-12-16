"""Real-image ("data target") feature banks: data/training/<model>/bank_data.pt (dino), bank_inception_data.pt, bank_clip_data.pt.

python scripts/make_data_bank.py --model sit    # or edm2

2 ImageNet-train images per class (seed 0, from the sorted file list), image i has class i % 1000 (like the teacher bank). Preprocessing is
the ADM / EDM2 dataset_tool center_crop_imagenet (BOX halving while min side >= 2 * size, BICUBIC to short side = size, centre crop), RGB uint8,
then / 255. Images are not saved; bank_data.json lists the files.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import PIL.Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
IMAGENET = Path("/scratch/gpfs/FHEIDE/data_original/imagenet/train")
SIZE = dict(sit=256, edm2=512)
PROTOCOL = "ADM center_crop_arr (= third_party/edm2/dataset_tool.py center_crop_imagenet): BOX halving while min side >= 2*size, BICUBIC to short side = size (round), centre crop; RGB uint8"


def center_crop(pil: PIL.Image.Image, size: int) -> np.ndarray:
    while min(*pil.size) >= 2 * size:
        pil = pil.resize(tuple(x // 2 for x in pil.size), resample=PIL.Image.Resampling.BOX)
    scale = size / min(*pil.size)
    pil = pil.resize(tuple(round(x * scale) for x in pil.size), resample=PIL.Image.Resampling.BICUBIC)
    arr = np.array(pil)
    y, x = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return arr[y:y + size, x:x + size]


def select(seed: int = 0, per_class: int = 2) -> list[tuple[str, int]]:
    """(relative path, class) of 2000 images, ordered so that image i has class i % 1000."""
    wnids = sorted(p.name for p in IMAGENET.iterdir() if p.is_dir())
    assert len(wnids) == 1000
    g = np.random.default_rng(seed)
    picks = []
    for c, w in enumerate(wnids):
        files = sorted(p.name for p in (IMAGENET / w).iterdir())
        picks.append([f"{w}/{files[i]}" for i in sorted(g.choice(len(files), per_class, replace=False))])
    return [(picks[c][r], c) for r in range(per_class) for c in range(1000)]


def load(path: str, size: int) -> torch.Tensor:
    arr = center_crop(PIL.Image.open(IMAGENET / path).convert("RGB"), size)
    return torch.from_numpy(arr).permute(2, 0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=SIZE, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    sel = select(args.seed)
    size = SIZE[args.model]
    import objective  # noqa: E402

    nets = {f: objective.FEATURES[f]() for f in ("dino", "inception", "clip")}
    banks = {f: [] for f in nets}
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for i in range(0, len(sel), 100):
            imgs = torch.stack(list(ex.map(lambda s: load(s[0], size), sel[i:i + 100]))).cuda().float() / 255
            for f, net in nets.items():
                banks[f].append(net(imgs).float().cpu())
            print(f"{i + 100}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "data" / "training" / args.model
    names = dict(dino="bank_data.pt", inception="bank_inception_data.pt", clip="bank_clip_data.pt")
    for f, name in names.items():
        assert not (out / name).exists(), f"{out / name} exists"
        torch.save(torch.cat(banks[f]), out / name)
    meta = dict(model=args.model, resolution=size, crop_protocol=PROTOCOL, seed=args.seed, n=len(sel),
                dims={f: int(torch.cat(banks[f]).shape[1]) for f in banks}, seconds=round(time.time() - t0),
                images=[dict(path=p, cls=c) for p, c in sel])
    (out / "bank_data.json").write_text(json.dumps(__import__("provenance").stamp(meta), indent=1))
    print("done", meta["dims"], meta["seconds"], "s")
