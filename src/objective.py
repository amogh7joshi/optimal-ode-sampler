"""Terminal cost: unbiased cubic-kernel MMD between DINOv2 features of sampled and teacher images (FeatureCost: another feature
network, same kernel); PairedLpips: the paired perceptual loss of GS. energy: unbiased energy distance (the energy objective);
InceptionFeatures / ClipFeatures: the FID network's pool3 and the CLIP ViT-L/14 image embedding as training features."""
import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DINO_REPO = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Features:
    """[CLS ; mean patch token] of DINOv2-B/14, each half L2-normalised, for images in [0, 1]."""

    def __init__(self, device: str = "cuda"):
        torch.hub.set_dir(os.path.expanduser("~/.cache/torch/hub"))
        self.net = torch.hub.load(DINO_REPO, "dinov2_vitb14", source="local").to(device).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        out = self.net.forward_features((x - self.mean) / self.std)
        halves = out["x_norm_clstoken"], out["x_norm_patchtokens"].float().mean(1)
        return torch.cat([F.normalize(h.float(), dim=-1) for h in halves], dim=-1)

    def of_samples(self, backbone, x: torch.Tensor, grad: bool = False) -> torch.Tensor:
        """Features of final samples, decoded in chunks; with grad=True each chunk is checkpointed unless the backbone sets
        feature_ckpt = False. Under bf16 autocast when backbone.amp (backbones.speedup)."""
        chunks = x.split(backbone.feature_chunk)

        def feats(c):
            if not getattr(backbone, "amp", False):
                return self(backbone.images(c))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self(backbone.images(c)).float()
        if grad:
            if not getattr(backbone, "feature_ckpt", True):
                return torch.cat([feats(c) for c in chunks])
            return torch.cat([checkpoint(feats, c, use_reentrant=False) for c in chunks])
        with torch.no_grad():
            return torch.cat([feats(c) for c in chunks])


def mmd2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Unbiased squared MMD with the kernel (x.y / d + 1)^3."""
    d, n, m = x.shape[1], len(x), len(y)
    kxx, kyy, kxy = ((p @ q.T / d + 1) ** 3 for p, q in ((x, x), (y, y), (x, y)))
    return (kxx.sum() - kxx.trace()) / (n * (n - 1)) + (kyy.sum() - kyy.trace()) / (m * (m - 1)) - 2 * kxy.mean()


class DinoCost:
    """Image cost: cubic-kernel MMD between DINOv2 features. DINO is loaded on first use."""

    def __init__(self):
        self.net = None

    def features(self, backbone, x: torch.Tensor, grad: bool = False) -> torch.Tensor:
        if self.net is None:
            self.net = Features()
        return self.net.of_samples(backbone, x, grad)

    def mmd(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """mmd2 with the bank self-term computed once per bank tensor (the bank is constant; Directive T speedup)."""
        if getattr(self, "_bank", None) is not y:  # the cached tensor is held, so its identity cannot be reused
            d, m = y.shape[1], len(y)
            kyy = (y @ y.T / d + 1) ** 3
            self._yy, self._bank = ((kyy.sum() - kyy.trace()) / (m * (m - 1))).detach(), y
        d, n = x.shape[1], len(x)
        kxx, kxy = (x @ x.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        return (kxx.sum() - kxx.trace()) / (n * (n - 1)) + self._yy - 2 * kxy.mean()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSL_R18 = os.path.join(ROOT, "consolidated/regularity_fnet/ckpt/simclr_r18/simclr_resnet18_encoder.pt")  # SimCLR, CIFAR-10, 32 px
VGG16 = os.path.expanduser("~/.cache/torch/hub/checkpoints/vgg16-397923af.pth")
VGG_TAPS = (3, 8, 15, 22, 29)  # relu1_2 .. relu5_3
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class Vgg16Features:
    """VGG16 LPIPS-style features at native resolution (consolidated/regularity_fnet/scripts/fnet.py make_vgg): per-tap
    channel-normalised relu1_2..relu5_3, spatially mean-pooled, concatenated, L2-normalised. Images in [0, 1]."""

    def __init__(self, device: str = "cuda"):
        import torchvision

        net = torchvision.models.vgg16()
        net.load_state_dict(torch.load(VGG16, map_location="cpu", weights_only=True))
        self.net = net.features[:VGG_TAPS[-1] + 1].to(device).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        h, outs = (images.float() - self.mean) / self.std, []
        for i, layer in enumerate(self.net):
            h = layer(h)
            if i in VGG_TAPS:
                outs.append(F.normalize(h, dim=1, eps=1e-10).mean((2, 3)))
        return F.normalize(torch.cat(outs, 1).float(), dim=-1)


class SslR18Features:
    """SimCLR ResNet-18 trained on CIFAR-10 at 32 px (fnet.py make_ssl): CIFAR-normalised input, 512-d pooled, L2-normalised.
    Only the 32 px CIFAR-10 checkpoint exists."""

    def __init__(self, device: str = "cuda"):
        import torchvision

        net = torchvision.models.resnet18()
        net.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool, net.fc = torch.nn.Identity(), torch.nn.Identity()
        net.load_state_dict(torch.load(SSL_R18, map_location="cpu", weights_only=True))
        self.net = net.to(device).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (CIFAR_MEAN, CIFAR_STD))

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        assert images.shape[-1] == 32, "the SimCLR ResNet-18 checkpoint is CIFAR-10 32 px only"
        return F.normalize(self.net((images.float() - self.mean) / self.std).float(), dim=-1)


class InceptionFeatures:
    """pool3 (2048-d) of the FID Inception-v3 (torch_fidelity inception-v3-compat, as src/metrics.ImageScorer), unnormalised, so
    the cubic kernel MMD on it is KID. Same TF-style bilinear resize to 299 and (x - 128) / 128 as the scorer, on 255 * images
    without the uint8 rounding (it has no gradient)."""

    def __init__(self, device: str = "cuda"):
        import torch_fidelity.feature_extractor_inceptionv3 as tfi

        self.tfi = tfi
        self.net = tfi.FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device).eval().requires_grad_(False)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        check, self.tfi.vassert = self.tfi.vassert, lambda *args: None  # the uint8-input assert only
        try:
            return self.net(images.float() * 255)[0].float()
        finally:
            self.tfi.vassert = check


CLIP_MODEL = "openai/clip-vit-large-patch14"
CLIP_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots")  # read directly: no hub lookup
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class ClipFeatures:
    """CLIP ViT-L/14 image embedding (projected pooled token, 768-d, L2-normalised) of images in [0, 1]: bicubic antialiased
    resize of the square image to 224 (as Features), CLIP mean / std. Weights from the local Hugging Face cache."""

    def __init__(self, device: str = "cuda"):
        from transformers import CLIPVisionModelWithProjection

        snapshot = os.path.join(CLIP_DIR, sorted(os.listdir(CLIP_DIR))[-1])
        self.net = CLIPVisionModelWithProjection.from_pretrained(snapshot, local_files_only=True).to(device).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (CLIP_MEAN, CLIP_STD))

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        return F.normalize(self.net(pixel_values=(x - self.mean) / self.std).image_embeds.float(), dim=-1)


FEATURES = dict(dino=Features, vgg16=Vgg16Features, ssl_r18=SslR18Features, inception=InceptionFeatures, clip=ClipFeatures)


def energy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Unbiased energy distance 2 E|x - y| - E|x - x'| - E|y - y'| (Euclidean; the within-set means over pairs i != j)."""
    def dist(p, q):
        return (p.square().sum(1)[:, None] + q.square().sum(1)[None] - 2 * p @ q.T).clamp_min(1e-12).sqrt()

    off = lambda d: d[~torch.eye(len(d), dtype=torch.bool, device=d.device)].mean()  # noqa: E731
    return 2 * dist(x, y).mean() - off(dist(x, x)) - off(dist(y, y))


class FeatureCost(DinoCost):
    """DinoCost (same cubic kernel, same chunked / checkpointed feature path) with another feature network of FEATURES."""

    def __init__(self, name: str = "dino"):
        super().__init__()
        self.name = name

    def features(self, backbone, x: torch.Tensor, grad: bool = False) -> torch.Tensor:
        if self.net is None:
            self.net = FEATURES[self.name]()
        return Features.of_samples(self.net, backbone, x, grad)


class PairedLpips:
    """Paired LPIPS-VGG per sample, as the official GS loss_lpips (third_party/GAS/src/gas/gs_wrapper.py): images in [-1, 1],
    bilinear resize to 224, clipped. Called on backbone sample-space tensors (decoded with backbone.images)."""

    def __init__(self, device: str = "cuda"):
        import lpips

        self.net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)

    def prep(self, backbone, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(backbone.images(x) * 2 - 1, size=224, mode="bilinear").clip(-1, 1)

    def __call__(self, backbone, x: torch.Tensor, ref: torch.Tensor, grad: bool = False) -> torch.Tensor:
        run = lambda a, b: self.net(self.prep(backbone, a), self.prep(backbone, b)).flatten()  # noqa: E731
        pairs = zip(x.split(backbone.feature_chunk), ref.split(backbone.feature_chunk))
        if grad:
            return torch.cat([checkpoint(run, a, b, use_reentrant=False) for a, b in pairs])
        with torch.no_grad():
            return torch.cat([run(a, b) for a, b in pairs])


class PointCost:
    """Point-cloud cost: unbiased Gaussian-kernel MMD^2 summed over several bandwidths, on the points themselves."""

    bandwidths, chunk = (0.05, 0.1, 0.2, 0.5, 1.0), 4096

    def __init__(self):
        self.cached = None

    def features(self, backbone, x: torch.Tensor, grad: bool = False) -> torch.Tensor:
        return x.flatten(1)

    def kernel_sum(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Sum of the multi-bandwidth kernel over all pairs, in row chunks."""
        total = 0
        for part in x.split(self.chunk):
            d = torch.cdist(part, y).square()
            total = total + sum(torch.exp(-d / (2 * b * b)).sum() for b in self.bandwidths)
        return total

    def mmd(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n, m, diag = len(x), len(y), len(self.bandwidths)
        if self.cached is None or self.cached[0] is not y:  # the teacher bank is the same tensor at every step
            with torch.no_grad():
                self.cached = y, (self.kernel_sum(y, y) - m * diag) / (m * (m - 1))
        return (self.kernel_sum(x, x) - n * diag) / (n * (n - 1)) + self.cached[1] - 2 * self.kernel_sum(x, y) / (n * m)
