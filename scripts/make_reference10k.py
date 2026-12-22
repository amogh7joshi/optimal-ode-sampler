"""10,000 real ImageNet images at 512 px as the precision / recall reference of EDM2 (data/references/imagenet512/real10k_features.npy).

python scripts/make_reference10k.py      (GPU, ~10 min)

ADM's own 512 batch (VIRTUAL_imagenet512.npz) holds 1,000 images; its 256 batch, used for SiT and FlowDCN, 10,000. Here 10 ImageNet-train
images per class (the split of the FID statistics), drawn with seed 10 from the sorted file lists, cropped as the EDM2 references are
(make_data_bank.center_crop = dataset_tool center_crop_imagenet), pool3 features of the FID Inception network. real10k.json: the file list and
the checks (FID of the 10,000 images and of ADM's 1,000 to the reference statistics; precision / recall of one half against the other).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from make_data_bank import PROTOCOL, load, select  # noqa: E402
from metrics import FeatureExtractorInceptionV3, Moments, frechet, precision_recall  # noqa: E402
from provenance import stamp  # noqa: E402

if __name__ == "__main__":
    folder = ROOT / "data/references/imagenet512"
    out = folder / "real10k_features.npy"
    assert not out.exists(), "refusing to overwrite"
    net, picks = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).cuda().eval(), select(seed=10, per_class=10)
    ref = np.load(folder / "fid.npz")

    def fid(f: torch.Tensor) -> float:
        m = Moments(2048)
        m.update(f)
        return frechet(*m.stats(), ref["mu"], ref["sigma"])

    with torch.no_grad(), ThreadPoolExecutor(8) as pool:
        rows = []
        for i in range(0, len(picks), 100):
            rows.append(net(torch.stack(list(pool.map(lambda p: load(p[0], 512), picks[i:i + 100]))).cuda())[0].float())
            print(i + 100, flush=True)
        f = torch.cat(rows)
        adm = torch.cat([net(torch.from_numpy(x).permute(0, 3, 1, 2).cuda())[0].float() for x in np.array_split(np.load(folder / "VIRTUAL_imagenet512.npz")["arr_0"], 20)])
        odd = torch.arange(len(f)).view(10, 1000)  # rows of 1,000 classes: both halves hold 5 images of every class
        halves = precision_recall(f[odd[:5].flatten()], f[odd[5:].flatten()])
        checks = dict(fid_real10k=fid(f), fid_adm1000=fid(adm), precision_recall_half_vs_half=halves, precision_recall_adm1000_vs_real10k=precision_recall(f, adm))
    assert f.shape == (10000, 2048) and bool(f.isfinite().all())
    np.save(out, f.cpu().numpy())
    (folder / "real10k.json").write_text(json.dumps(stamp(dict(protocol=PROTOCOL, selection="10 per class, seed 10", checks=checks, images=picks)), indent=1))
    print(checks)
