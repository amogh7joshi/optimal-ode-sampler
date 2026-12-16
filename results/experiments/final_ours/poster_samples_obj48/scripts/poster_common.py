import json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

CLASSES = [180, 198, 214, 230, 247, 410, 429, 431, 463, 465, 478, 491, 531, 532, 533, 536, 543, 544, 546, 605, 634, 668, 677, 678, 679, 687, 712, 725, 738, 757, 760, 769, 774, 781, 809, 815, 818, 836, 839, 870, 878, 891, 897, 901, 917, 930, 932, 938]  # objects (398-980, 999) + dogs (151-268) only; numpy RandomState(20261212).permutation, first 48 not used before
CAP = 32
CHUNK = 8
SEED_RULE = ('per class, noise seeds 0,1,2,... rendering only the reference; accept the first seed whose reference is top-1 classified as the class by torchvision VGG16 (ImageNet-1k, standard class order; the TF Inception-v3 of IS/FID uses a non-standard class order); '
             f'cap {CAP} seeds; fallback = first seed with the class in the top-5 (flagged), else seed 0 (flagged). All 4 pairs chosen before any 4-NFE method is rendered. Evaluated in chunks of {CHUNK} but accepted in seed order.')


def pick(records, cls):
    """records: list of dicts per seed in order (seed, top1, p_top1, p_cls, rank_cls); returns (chosen record, mode, rejected records)."""
    for i, r in enumerate(records):
        if r['top1'] == cls:
            return r, 'top1', records[:i]
    for i, r in enumerate(records):
        if r['rank_cls'] < 5:
            return r, 'fallback_top5', records[:i]
    return records[0], 'fallback_seed0_no_top5', []


def classify_record(probs, seeds, cls):
    out = []
    p = torch.as_tensor(probs, dtype=torch.float64)
    for i, s in enumerate(seeds):
        order = torch.argsort(p[i], descending=True)
        out.append(dict(seed=int(s), top1=int(order[0]), p_top1=float(p[i, order[0]]), p_cls=float(p[i, cls]), rank_cls=int((order == cls).nonzero()[0, 0])))
    return out


def save_png(arr_chw, path):
    Image.fromarray(np.asarray(arr_chw.cpu().permute(1, 2, 0)).astype(np.uint8)).save(path)


VGG = None


def vgg_probs(img_uint8):
    """Softmax over the 1000 standard ImageNet classes for uint8 images [B,3,H,W] (torchvision VGG16, cached weights)."""
    global VGG
    if VGG is None:
        VGG = torchvision.models.vgg16()
        VGG.load_state_dict(torch.load(f'{torch.hub.get_dir()}/checkpoints/vgg16-397923af.pth', map_location='cpu'))
        VGG = VGG.cuda().eval()
    x = img_uint8.cuda().float() / 255
    x = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
    with torch.no_grad():
        return torch.softmax(VGG((x - mean) / std).double(), 1).cpu()
