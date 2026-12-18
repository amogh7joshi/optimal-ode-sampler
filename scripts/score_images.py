"""Score existing ImageNet image sets with the metrics of evaluate.py (FID, IS, CLIP class metrics, ...): no model is run.

python scripts/score_images.py --dataset imagenet256 --val DIR --val-labels val.txt --out SCORES.json     (real validation images)
python scripts/score_images.py --dataset imagenet512 --packs PART0.zip PART1.zip --out SCORES.json        (evaluate.py --pack shards)

--val: the ILSVRC validation JPEGs, centre-cropped to the dataset's resolution as the ADM / EDM2 references are; --val-labels: lines
"file index" with the class index 0-999. Order: file name (random classes), which sets the splits of the Inception Score.
--packs: image_pack zips with their labels in the manifest, scored in order of start_index.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import image_pack
from metrics import ImageScorer
from provenance import stamp


def centre_crop(image: Image.Image, size: int) -> np.ndarray:
    """center_crop_arr of guided-diffusion (ADM), also EDM2's center-crop-dhariwal: halve by box, bicubic to the short side, crop."""
    while min(image.size) >= 2 * size:
        image = image.resize(tuple(s // 2 for s in image.size), resample=Image.Resampling.BOX)
    scale = size / min(image.size)
    x = np.asarray(image.resize(tuple(round(s * scale) for s in image.size), resample=Image.Resampling.BICUBIC))
    top, left = ((s - size) // 2 for s in x.shape[:2])
    return x[top:top + size, left:left + size]


class Validation(torch.utils.data.Dataset):
    def __init__(self, folder: str, labels: str, size: int):
        self.folder, self.size = Path(folder), size
        self.items = sorted((name, int(index)) for name, index in (line.split() for line in Path(labels).read_text().splitlines()))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        name, label = self.items[i]
        with Image.open(self.folder / name) as image:
            return torch.from_numpy(centre_crop(image.convert("RGB"), self.size).copy()), label


def packed(paths: list[str], batch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    import zipfile

    def manifest(path: str) -> dict:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("manifest.json"))

    parts = sorted(((m.get("start_index", 0), m["labels"], p) for p in paths for m in [manifest(p)]), key=lambda part: part[0])
    for k, (start, labels, path) in enumerate(parts):
        assert start == sum(len(p[1]) for p in parts[:k]), "the packs do not form one contiguous set"
        for index in torch.arange(len(labels)).split(batch):
            yield torch.from_numpy(image_pack.load(path, index.tolist())), torch.tensor(labels)[index]


@torch.no_grad()
def main(dataset: str, val: str | None, val_labels: str | None, packs: list[str] | None, dino: bool, out: str, batch: int = 100) -> None:
    start = time.time()
    scorer = ImageScorer(SimpleNamespace(references=backbones.DATA / "references" / dataset), dino)
    if val:
        batches = torch.utils.data.DataLoader(Validation(val, val_labels, int(dataset.removeprefix("imagenet"))), batch, num_workers=8)
    else:
        batches = packed(packs, batch)
    for images, labels in batches:
        scorer.update(images.permute(0, 3, 1, 2).cuda(), labels.cuda())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    source = dict(images="ImageNet validation", folder=val) if val else dict(images="packs", packs=packs)
    result = dict(dataset=dataset, **source, **scorer.result(), **scorer.save_classes(out), seconds=round(time.time() - start))
    Path(out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("imagenet256", "imagenet512"), required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--val", help="folder of the ILSVRC validation JPEGs")
    what.add_argument("--packs", nargs="+", help="image_pack zips of evaluate.py --pack")
    ap.add_argument("--val-labels", help='"file index" lines (with --val)')
    ap.add_argument("--no-dino", dest="dino", action="store_false")
    ap.add_argument("--out", required=True, help="score JSON to write")
    main(**vars(ap.parse_args()))
