"""Streaming image metrics on the GPU: FID, sFID, IS, precision / recall, FD-DINOv2 and, for ImageNet labels, the CLIP class
metrics. No features are written to disk."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

import backbones
from imagenet_prompts import CLASSES, TEMPLATES
from objective import CLIP_DIR, DINO_REPO, MEAN, STD, ClipFeatures

POT = backbones.THIRD_PARTY / "pot"


class Moments:
    """Running mean and covariance."""

    def __init__(self, dim: int):
        self.n = 0
        self.total = torch.zeros(dim, dtype=torch.float64, device="cuda")
        self.outer = torch.zeros(dim, dim, dtype=torch.float64, device="cuda")

    def update(self, f: torch.Tensor) -> None:
        f = f.double()
        self.n += len(f)
        self.total += f.sum(0)
        self.outer += f.T @ f

    def stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.total / self.n
        return mean, (self.outer - self.n * torch.outer(mean, mean)) / (self.n - 1)


def frechet(mean: torch.Tensor, cov: torch.Tensor, ref_mean: np.ndarray, ref_cov: np.ndarray) -> float:
    ref_mean, ref_cov = (torch.as_tensor(v, dtype=torch.float64, device="cuda") for v in (ref_mean, ref_cov))
    w, v = torch.linalg.eigh(ref_cov)
    root = (v * w.clamp_min(0).sqrt()) @ v.T
    cross = torch.linalg.eigvalsh(root @ cov @ root).clamp_min(0).sqrt().sum()
    return float((mean - ref_mean).square().sum() + cov.trace() + ref_cov.trace() - 2 * cross)


def squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Rounded to fp16 after each operation like the ADM evaluator, whose ties shift precision / recall by 0.001."""
    p, q = x.half().float(), y.half().float()
    d = (p.square().sum(1).half()[:, None] - 2 * (p @ q.T).half()) + q.square().sum(1).half()[None]
    return d.clamp_min(0).float() if d.isfinite().all() else torch.cdist(x, y).square()


def precision_recall(ref: torch.Tensor, gen: torch.Tensor, k: int = 3, chunk: int = 10000) -> tuple[float, float]:
    """Share of each set inside the other's k-nearest-neighbour manifold (ADM protocol)."""
    def radii(x: torch.Tensor) -> torch.Tensor:
        rows = (torch.cat([squared_distances(p, q) for q in x.split(chunk)], 1) for p in x.split(chunk))
        return torch.cat([r.topk(k + 1, largest=False).values[:, -1] for r in rows])

    ref_radii, gen_radii = radii(ref), radii(gen)
    inside, covered = 0, torch.zeros(len(ref), dtype=torch.bool, device="cuda")
    for part, r in zip(gen.split(chunk), gen_radii.split(chunk)):
        d = squared_distances(part, ref)
        inside += int((d <= ref_radii).any(1).sum())
        covered |= (d <= r[:, None]).any(0)
    return inside / len(gen), float(covered.double().mean())


class ClipClasses:
    """CLIP ViT-L/14 zero-shot scores of images against the 1,000 ImageNet classes. Text embedding of a class: the 80 prompts are
    embedded and normalised, averaged and normalised again (the official zero-shot classifier)."""

    def __init__(self):
        self.image = ClipFeatures()
        self.text = self.class_embeddings()

    @staticmethod
    @torch.no_grad()
    def class_embeddings(batch: int = 25) -> torch.Tensor:
        """[768, 1000]; batch counts classes (80 prompts each)."""
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer  # slow import

        snapshot = max(Path(CLIP_DIR).iterdir())
        net = CLIPTextModelWithProjection.from_pretrained(snapshot, local_files_only=True).cuda().eval()
        tokenizer, rows = CLIPTokenizer.from_pretrained(snapshot, local_files_only=True), []
        for i in range(0, len(CLASSES), batch):
            prompts = [t.format(c) for c in CLASSES[i:i + batch] for t in TEMPLATES]
            tokens = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
            rows.append(F.normalize(net(**tokens).text_embeds.float(), dim=-1).view(-1, len(TEMPLATES), 768).mean(1))
        return F.normalize(torch.cat(rows), dim=-1).T

    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """uint8 square images, class indices -> [label, cosine to the class text, top-1 hit, top-5 hit] per image. Resize: bicubic,
        antialiased, no crop, clipped to the pixel range as PIL does. Classes with the same text (two pairs) tie and count as hits."""
        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", antialias=True).clamp(0, 255) / 255
        cosine = self.image(x) @ self.text
        own = cosine.gather(1, labels[:, None])
        rank = (cosine > own + 1e-6).sum(1)
        return torch.stack([labels.double(), own[:, 0].double(), (rank < 1).double(), (rank < 5).double()], 1)


class ImageScorer:
    """Feed uint8 NCHW batches with update(), read all metrics with result(). References live in data/references/<dataset>.
    Batches given with their ImageNet class labels are also scored by CLIP: clip_score (100 x mean cosine), clip_top1, clip_top5.
    Precision / recall (k = 3, pool3) against the ADM reference images: ImageNet 256 the stored features of its 10,000 images, ImageNet
    512 the 1,000 images of VIRTUAL_imagenet512.npz (features recomputed here), so the two models' values are not comparable."""

    def __init__(self, backbone: backbones.ImageBackbone, dino: bool = True):
        self.folder = backbone.references
        self.adm = (self.folder / "fid_features.npy").exists()  # ImageNet 256 uses the full ADM protocol
        self.known = self.folder / "VIRTUAL_imagenet512.npz"  # ADM reference batch without stored features
        self.manifold = self.adm or self.known.exists()
        self.net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).cuda().eval()
        self.clip, self.clips = None, []
        self.net.Mixed_6d.branch1x1.register_forward_hook(self.keep_spatial)
        self.pool, self.spatial, self.dino = Moments(2048), Moments(2023), Moments(1024) if dino else None
        self.features, self.probs, self.tap = [], [], None
        if dino:
            self.dino_net = torch.hub.load(DINO_REPO, "dinov2_vitl14", source="local").cuda().eval().requires_grad_(False)
            self.mean, self.std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (MEAN, STD))

    def keep_spatial(self, module: torch.nn.Module, args: tuple, out: torch.Tensor) -> None:
        self.tap = out[:, :7].permute(0, 2, 3, 1).flatten(1)

    @torch.no_grad()
    def update(self, images: torch.Tensor, labels: torch.Tensor | None = None) -> None:
        pool, logits = self.net(images)
        self.pool.update(pool)
        self.probs.append(logits.double().softmax(1))
        if labels is not None:
            self.clip = self.clip or ClipClasses()
            self.clips += [self.clip(x, y) for x, y in zip(images.split(64), labels.split(64))]
        if self.adm:
            self.spatial.update(self.tap)
        if self.manifold:
            self.features.append(pool.float())
        if self.dino:
            for part in images.split(64):
                x = F.interpolate(part.float(), size=(224, 224), mode="bicubic", antialias=True) / 255
                self.dino.update(self.dino_net((x - self.mean) / self.std))

    def result(self) -> dict[str, float]:
        ref = np.load(self.folder / "fid.npz")
        out = dict(n=self.pool.n, fid=frechet(*self.pool.stats(), ref["mu"], ref["sigma"]))
        scores = [(q * (q.log() - q.mean(0).log())).sum(1).mean().exp().item() for q in torch.cat(self.probs).split(5000)]
        out.update(inception_score=float(np.mean(scores)), inception_score_sd=float(np.std(scores)))  # 10 splits of 50k
        if self.clips:
            cosine, top1, top5 = torch.cat(self.clips)[:, 1:].mean(0).tolist()
            out.update(clip_score=100 * cosine, clip_top1=top1, clip_top5=top5)
        if self.adm:
            out["sfid"] = frechet(*self.spatial.stats(), ref["mu_s"], ref["sigma_s"])
        if self.manifold:
            out["precision"], out["recall"] = precision_recall(self.reference_features(), torch.cat(self.features))
        if self.dino:
            ref = np.load(self.folder / "dino.npz")
            out["fd_dinov2"] = frechet(*self.dino.stats(), ref["mu"], ref["sigma"])
        return out

    @torch.no_grad()
    def reference_features(self) -> torch.Tensor:
        """pool3 features of the ADM reference images."""
        if self.adm:
            return torch.from_numpy(np.load(self.folder / "fid_features.npy")).cuda()
        images = torch.from_numpy(np.load(self.known)["arr_0"])
        return torch.cat([self.net(x.cuda().permute(0, 3, 1, 2))[0].float() for x in images.split(50)])

    def save_classes(self, scores: str | Path) -> dict[str, str]:
        """Write the CLIP metrics of each class next to the score JSON (<stem>_clip_classes.csv); {} without labels."""
        if not self.clips:
            return {}
        rows, path = torch.cat(self.clips), Path(scores).with_name(Path(scores).stem + "_clip_classes.csv")
        n = torch.zeros(len(CLASSES), dtype=torch.float64, device="cuda").index_add(0, rows[:, 0].long(), torch.ones(len(rows), dtype=torch.float64, device="cuda"))
        mean = torch.zeros(len(CLASSES), 3, dtype=torch.float64, device="cuda").index_add(0, rows[:, 0].long(), rows[:, 1:]) / n[:, None]
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["class", "name", "n", "clip_score", "clip_top1", "clip_top5"])
            out.writerows([i, c, int(k), 100 * s, a, b] for i, (c, k, (s, a, b)) in enumerate(zip(CLASSES, n.tolist(), mean.tolist())))
        return dict(clip_classes=str(path))


def exact_w2(x: np.ndarray, y: np.ndarray) -> float:
    """Exact W2 between two empirical measures (POT earth mover, float64)."""
    sys.path.insert(0, str(POT))
    import ot

    cost = ot.dist(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return float(np.sqrt(ot.emd2([], [], cost, numItermax=10**9)))


def sliced_w2(x: torch.Tensor, y: torch.Tensor, projections: int = 1000, seed: int = 0) -> float:
    """Sliced W2 over random directions in the plane, for equal-size sets."""
    theta = torch.rand(projections, generator=torch.Generator().manual_seed(seed)) * math.pi
    P = torch.stack([theta.cos(), theta.sin()], 1).double()
    px, py = (torch.sort(torch.as_tensor(v).double() @ P.T, 0)[0] for v in (x, y))
    return float(((px - py) ** 2).mean().sqrt())


class PointScorer:
    """Feed 2-D points with update(), read exact and sliced W2 with result(). References: data/references/toy_<dataset>/data.pt."""

    exact_n = 10000

    def __init__(self, backbone: backbones.Backbone):
        self.ref, self.points = torch.load(backbone.references / "data.pt"), []

    def update(self, points: torch.Tensor, labels: None = None) -> None:
        self.points.append(points.double().cpu())

    def result(self) -> dict[str, float]:
        """W2 of the first 10k samples to `exact`, sliced W2 of all samples to `sliced`, and the data-vs-data floors."""
        x = torch.cat(self.points)
        n = min(len(x), len(self.ref["sliced"]))
        return dict(
            n=len(x),
            w2=exact_w2(x[: self.exact_n], self.ref["exact"]),
            sw2=sliced_w2(x[:n], self.ref["sliced"][:n]),
            floor_w2=exact_w2(self.ref["exact"], self.ref["floor_exact"]),
            floor_sw2=sliced_w2(self.ref["sliced"], self.ref["floor_sliced"]),
        )
