"""SD1.5 MS-COCO generation + feature extraction for one (method, NFE, shard), GAS sd-v1 protocol.

Model, CFG wrapper, prompts, noise and image quantisation are the official GAS code (R/edm_cifar/vendor/b2/GAS, configs/sd/coco.yaml):
SD v1.5 emaonly weights through the CompVis LDM code, CFG 7.5 inside the eps model (1 NFE = 1 batched cond+uncond call),
latents 4x64x64, seed s -> noise StackedRandomGenerator(s), prompt coco_captions[s % 30000], eval seeds 30000-59999.
No images are kept: per 256-seed chunk (resumable) we store Inception-v3 pool features (EDM detector, as GAS fid.py), CLIP ViT-L/14 scores and DINOv2-B CLS.
"""
import argparse
import os
import pickle
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT.parent
GAS = R / 'edm_cifar' / 'vendor' / 'b2' / 'GAS'
sys.path.insert(0, str(GAS))
sys.path.append(str(GAS.parent / 'pylib'))
# the GAS 'src' package is registered explicitly so it cannot collide with the repo's 'src'
src_pkg = types.ModuleType('src')
src_pkg.__path__ = [str(GAS / 'src')]
sys.modules['src'] = src_pkg

from huggingface_hub import hf_hub_download  # noqa: E402
from ml_collections import ConfigDict  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import CLIPModel, CLIPTokenizer  # noqa: E402
from src.gas.base_model import SDModel  # noqa: E402
from src.gas.models import get_gs_wrapper  # noqa: E402
from src.gas.sampling_algs import ipndm_sampler  # noqa: E402
from src.gas.uni_pc import UniPC  # noqa: E402
from src.ldm.util import instantiate_from_config  # noqa: E402

SD_REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
SD_FILE = 'v1-5-pruned-emaonly.safetensors'
STUDENTS = 'bayes-group-diffusion/GAS-students'
INCEPTION_PKL = R / 'edm_cifar' / 'ckpt' / 'inception-2015-12-05.pkl'
DINO_HUB = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
CAPTIONS = ROOT / 'data' / 'coco_captions.txt'
# AYS SD1.5 10-step sigmas (Sabour et al. 2024 project page); other N by log-linear interpolation as the page prescribes
AYS_SD15 = [14.615, 6.475, 3.861, 2.697, 1.886, 1.396, 0.963, 0.652, 0.399, 0.152, 0.029]
CHUNK = 256
IMNET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMNET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)


class SD15(SDModel):
    """GAS SDModel; only the weight source differs (HF-cached emaonly safetensors = the v1-5-pruned-emaonly.ckpt state_dict)."""

    def load_model(self, path):
        config = ConfigDict(OmegaConf.load(path))
        net = instantiate_from_config(config.model)
        net.load_state_dict(load_file(hf_hub_download(SD_REPO, SD_FILE)), strict=False)
        for p in net.parameters():
            p.requires_grad = False
        net.eval()
        net.to(self.device)
        return net


def load_sd(device):
    cfg = ConfigDict(OmegaConf.to_container(OmegaConf.load(GAS / 'configs' / 'sd' / 'coco.yaml')))
    mc = cfg.model
    mc.path = str(GAS / 'configs' / 'sd' / 'v1-inference.yaml')
    mc.prompts_path = str(CAPTIONS)
    mc.t_eps = cfg.student_solver_config.t_eps
    mc.guidance_scale = cfg.student_solver_config.guidance_scale
    return SD15(mc, device), cfg


def stacked_noise(seeds, shape, device):
    return torch.stack([torch.randn(shape, generator=torch.Generator(device).manual_seed(int(s) % (1 << 32)), device=device) for s in seeds])


def ays_sigmas(n):
    if n == 10:
        return np.array(AYS_SD15)
    xs = np.linspace(0, 1, len(AYS_SD15))
    return np.exp(np.interp(np.linspace(0, 1, n + 1), xs, np.log(AYS_SD15)))


def time_grid(model, n, kind, t_eps):
    ns = model.ns
    if kind == 'time_uniform':
        return torch.linspace(1., t_eps, n + 1, device=model.device)
    if kind == 'logSNR':
        l0 = ns.marginal_lambda(torch.tensor(1., device=model.device))
        l1 = ns.marginal_lambda(torch.tensor(t_eps, device=model.device))
        return ns.inverse_lambda(torch.linspace(l0.item(), l1.item(), n + 1, device=model.device))
    if kind == 'ays':
        return ns.inverse_lambda(-torch.log(torch.tensor(ays_sigmas(n), device=model.device, dtype=torch.float32))).float()
    raise ValueError(kind)


def dpmpp_multistep(model, x, ts, order):
    """DPM-Solver++ (data prediction) multistep, order 1 = DDIM; lower_order_final for < 10 steps as in the reference DPM-Solver code."""
    ns = model.ns
    n = len(ts) - 1
    x0_prev, h_prev = None, None
    for i in range(n):
        s, t = ts[i], ts[i + 1]
        eps = model.model_fn(x, s.reshape(1))
        x0 = (x - ns.marginal_std(s) * eps) / ns.marginal_alpha(s)
        h = ns.marginal_lambda(t) - ns.marginal_lambda(s)
        step_order = min(order, i + 1, n - i if n < 10 else order)
        if step_order == 1:
            d = x0
        else:
            r = h_prev / h
            d = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * x0_prev
        x = (ns.marginal_std(t) / ns.marginal_std(s)) * x - ns.marginal_alpha(t) * torch.expm1(-h) * d
        x0_prev, h_prev = x0, h
    return x


def sample(model, cfg, method, n, noise, prompts, gsw):
    t_eps = cfg.student_solver_config.t_eps
    if method in ('gs', 'gas'):
        return gsw.student_sampler_fn(noise=noise, condition=prompts, decode=True)[1]
    if method == 'ipndm_gits':
        sc = ConfigDict(dict(steps=n, order=cfg.teacher_solver_config.order, t_eps=t_eps))
        return ipndm_sampler(model=model, noise=noise, solver_config=sc, condition=prompts)[1]
    model.set_condition(prompts)
    if method == 'unipc':
        lat = UniPC(model.model_fn, model.ns, variant='bh2').sample(noise, steps=n, t_start=1., t_end=t_eps, order=2, skip_type='time_uniform',
                                                                    method='multistep', denoise_to_zero=False, lower_order_final=True)
    elif method == 'ddim':
        lat = dpmpp_multistep(model, noise, time_grid(model, n, 'time_uniform', t_eps), 1)
    elif method == 'dpmpp2m':
        lat = dpmpp_multistep(model, noise, time_grid(model, n, 'time_uniform', t_eps), 2)
    elif method == 'dpmpp2m_logsnr':
        lat = dpmpp_multistep(model, noise, time_grid(model, n, 'logSNR', t_eps), 2)
    elif method == 'ays_dpmpp2m':
        lat = dpmpp_multistep(model, noise, time_grid(model, n, 'ays', t_eps), 2)
    else:
        raise ValueError(method)
    return model.decode(lat)


def load_student(model, cfg, method, n):
    sc = cfg.student_solver_config
    sc.loss_config.loss_type = 'GS'
    sc.steps = n
    sc.order = n
    gsw = get_gs_wrapper(model, sc)
    gsw.load_checkpoint(checkpoint_path=hf_hub_download(STUDENTS, 'sd-v1/%s_NFE=%d' % (method.upper(), n)))
    return gsw


def embed(out):
    return out if torch.is_tensor(out) else out.pooler_output


def features(img_u8, prompts, inception, clip, tok, dino):
    """img_u8: [B,3,512,512] uint8 (GAS custom_to_np quantisation)."""
    dev = img_u8.device
    inc = inception(img_u8, return_features=True).float()
    x = img_u8.float() / 255.
    xc = F.interpolate(x, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    ie = F.normalize(embed(clip.get_image_features(pixel_values=(xc - CLIP_MEAN.to(dev)) / CLIP_STD.to(dev))), dim=-1)
    tk = tok(list(prompts), padding='max_length', truncation=True, max_length=77, return_tensors='pt').to(dev)
    te = F.normalize(embed(clip.get_text_features(**tk)), dim=-1)
    cs = (100 * (ie * te).sum(-1)).clamp(min=0)
    dn = F.normalize(dino((xc - IMNET_MEAN.to(dev)) / IMNET_STD.to(dev)).float(), dim=-1)
    return inc.cpu().numpy(), cs.float().cpu().numpy(), dn.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['ipndm_gits', 'gs', 'gas', 'ddim', 'dpmpp2m', 'dpmpp2m_logsnr', 'unipc', 'ays_dpmpp2m'])
    ap.add_argument('--nfe', type=int, required=True)
    ap.add_argument('--seed-start', type=int, default=30000)
    ap.add_argument('--num', type=int, default=30000)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', default=str(ROOT / 'runs'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--cleanup', action='store_true')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda')
    seeds = np.array_split(np.arange(a.seed_start, a.seed_start + a.num), a.nshards)[a.shard]
    name = '%s_N%d%s' % (a.method, a.nfe, a.tag)
    odir = Path(a.out) / name
    odir.mkdir(parents=True, exist_ok=True)
    chunks = [c for c in np.split(seeds, np.arange(CHUNK, len(seeds), CHUNK)) if not (odir / ('c%06d_%d.npz' % (c[0], len(c)))).exists()]
    if not chunks:
        print('all chunks exist', odir)
        return
    model, cfg = load_sd(dev)
    gsw = load_student(model, cfg, a.method, a.nfe) if a.method in ('gs', 'gas') else None
    with open(INCEPTION_PKL, 'rb') as f:
        inception = pickle.load(f).to(dev).eval()
    clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(dev).eval()
    tok = CLIPTokenizer.from_pretrained('openai/clip-vit-large-patch14')
    torch.hub.set_dir(os.path.expanduser('~/.cache/torch/hub'))
    dino = torch.hub.load(DINO_HUB, 'dinov2_vitb14', source='local', pretrained=True).to(dev).eval()
    t0, done = time.time(), 0
    for c in chunks:
        inc_l, cs_l, dn_l = [], [], []
        for b0 in range(0, len(c), a.batch):
            bs = c[b0:b0 + a.batch]
            noise = stacked_noise(bs, (4, model.image_size, model.image_size), dev)
            prompts = model.iterate_condition(bs.tolist())
            with torch.no_grad():
                img = sample(model, cfg, a.method, a.nfe, noise, prompts, gsw)
                img_u8 = ((img.float() + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                inc, cs, dn = features(img_u8, prompts, inception, clip, tok, dino)
            inc_l.append(inc)
            cs_l.append(cs)
            dn_l.append(dn)
        done += len(c)
        np.savez(odir / ('c%06d_%d.npz' % (c[0], len(c))), seeds=c, inception=np.concatenate(inc_l), clip=np.concatenate(cs_l), dino=np.concatenate(dn_l).astype(np.float16))
        print('%s shard %d: %d/%d new  %.3f s/img  clip %.2f' % (name, a.shard, done, sum(len(x) for x in chunks), (time.time() - t0) / done, float(np.concatenate(cs_l).mean())), flush=True)
    if a.cleanup:
        shutil.rmtree(odir)
        print('smoke dir removed', odir)


if __name__ == '__main__':
    main()
