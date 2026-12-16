"""High-accuracy teacher data (calib / val / test refs and the DINOv2 feature bank) of a latent-flow backbone at a given guidance.

python scripts/make_teacher_data.py --model sit --guidance 2.0 --out data/training/sit_cfg2.0
python scripts/make_teacher_data.py --model sit --guidance 1.375 --splits val,calib_s123 --out /tmp/x --compare data/training/sit

Replicates the recipe of data/training/sit (CFG 1.375), see docs/cfg_ablation_audit.md: noise = randn(n,4,32,32) then labels =
randint(0,1000,(n,)) from one torch.Generator(seed) (bank: noise only, label = index % 1000, 2000 of make_pairs(2, 10000));
ref = torchdiffeq dopri5 rtol = atol = 1e-5 on t in [0, 1] (t = 0 noise, t = 1 data), TF32 on, batch 128 (bank: halves of 1000,
batch 125, as final_flow.py bank); the bank decodes refs to uint8 with the SD VAE and takes [CLS ; mean patch] DINOv2-B/14 (src/objective.Features).
Existing split files are skipped (resumable). --compare DIR|nocfg: before solving, noise/labels must be bit-identical to the
reference files (else exit 1); after solving, the ref differences are reported (written to <out>/compare.json).
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchcfm-vendor"))  # vendored torchdiffeq 0.2.5 (the historical teacher)
import backbones  # noqa: E402
from provenance import stamp  # noqa: E402
from objective import Features  # noqa: E402
from torchdiffeq import odeint  # noqa: E402

# split -> (noise seed, n); calib_s<seed>: seeds 123/124/125 use noise seeds 30/40/50, val is seed 31 for every training seed
SPLITS = dict(calib_s123=(30, 1000), calib_s124=(40, 1000), calib_s125=(50, 1000), val=(31, 256), test=(1, 1000))
HIST_NOCFG = dict(calib_s123="results/experiments/sit_xl2/controlled/refs_calib_nocfg.pt", val="results/experiments/sit_xl2/controlled/refs_val_nocfg.pt", test="results/experiments/sit_xl2/refs_test_nocfg.pt")
SOLVER = dict(method="dopri5", rtol=1e-5, atol=1e-5, t_span=[0.0, 1.0], batch=128, bank_batch=125, bank_halves=1000, tf32=True)


def make_pairs(seed: int, n: int, balanced: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, 4, 32, 32, generator=g)
    return noise, torch.arange(n) % 1000 if balanced else torch.randint(0, 1000, (n,), generator=g)


@torch.no_grad()
def teacher(bb, noise: torch.Tensor, y: torch.Tensor, batch: int) -> tuple[torch.Tensor, list[int]]:
    """dopri5 on the guided velocity, one adaptive solve per batch (as sit_common.reference); returns (latents at t=1, NFE per batch)."""
    outs, nfes = [], []
    for i in range(0, len(noise), batch):
        x, yy, count = noise[i:i + batch].cuda(), y[i:i + batch].cuda(), [0]

        def f(t, s):
            count[0] += 1
            return bb.velocity(s, t, yy)

        outs.append(odeint(f, x, torch.tensor([0.0, 1.0], device="cuda"), rtol=1e-5, atol=1e-5, method="dopri5")[-1].cpu())
        nfes.append(count[0])
    return torch.cat(outs), nfes


@torch.no_grad()
def decode_uint8(bb, z: torch.Tensor, batch: int = 50) -> torch.Tensor:
    """Historical sit_common.decode: VAE decode, (img + 1) * 127.5, round, clamp, uint8."""
    return torch.cat([((bb.vae.decode(z[i:i + batch].cuda() / 0.18215).sample + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu() for i in range(0, len(z), batch)])


@torch.no_grad()
def bank_feats(feat: Features, imgs: torch.Tensor) -> torch.Tensor:
    return torch.cat([feat(imgs[i:i + 100].cuda().float() / 255).cpu() for i in range(0, len(imgs), 100)])


def load_ref(spec: str, split: str) -> dict | torch.Tensor:
    """Reference file of a split: new format (<dir>/<split>.pt) or the historical nocfg files; returns dict(noise, label, ref) or the bank tensor."""
    if spec == "nocfg":
        d = torch.load(ROOT / HIST_NOCFG[split], map_location="cpu")
        d = d[next(k for k in d if k in ("calib", "val", "test"))]
        return dict(noise=d["noise"], label=d["y"], ref=d["ref"])
    return torch.load(ROOT / spec / f"{split}.pt", map_location="cpu")


def compare(spec: str, split: str, noise, y) -> None:
    if split == "bank" or (spec == "nocfg" and split not in HIST_NOCFG):
        return
    r = load_ref(spec, split)
    if not (torch.equal(r["noise"], noise) and torch.equal(r["label"], y)):
        sys.exit(f"ABORT: noise/labels of {split} differ from {spec}")
    print(f"{split}: noise and labels bit-identical to {spec}", flush=True)


def diff_report(spec: str, split: str, ref: torch.Tensor) -> dict | None:
    if (spec == "nocfg" and split not in HIST_NOCFG) or split == "bank":
        return None
    r = load_ref(spec, split)["ref"]
    d = (ref - r).abs()
    out = dict(max_abs=float(d.max()), mean_abs=float(d.mean()), rel_l2=float((ref - r).norm() / r.norm()), identical=bool(torch.equal(ref, r)))
    print(f"{split}: ref vs {spec}: {out}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sit")
    p.add_argument("--guidance", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", default=",".join([*SPLITS, "bank"]))
    p.add_argument("--compare", default=None, help="folder with the same-named split files, or 'nocfg' (historical CFG-1.0 refs)")
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    splits = a.splits.split(",")
    todo = [s for s in splits if not (out / f"{s}.pt").exists()]
    if a.compare:  # cheap abort before any solve
        for s in splits:
            if s in SPLITS:
                compare(a.compare, s, *make_pairs(SPLITS[s][0], SPLITS[s][1]))
    bb = backbones.LatentFlow(a.model, guidance=a.guidance)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else dict(splits={})
    meta.update(model=a.model, guidance=a.guidance, guidance_form="uncond + g * (cond - uncond) on all 4 channels (backbones.LatentFlow.velocity); g = 1: conditional net",
                teacher=SOLVER, noise_seeds=dict(SPLITS, bank=(2, 2000)), script="scripts/make_teacher_data.py", generated=datetime.datetime.now().isoformat(timespec="seconds"))
    diffs = {}
    for s in todo:
        t0 = time.time()
        if s == "bank":
            noise, y = make_pairs(2, 10000, balanced=True)
            noise, y = noise[:2000], y[:2000]
            zs, nfe = [], []
            for h in range(0, 2000, SOLVER["bank_halves"]):
                z, n = teacher(bb, noise[h:h + 1000], y[h:h + 1000], SOLVER["bank_batch"])
                zs.append(z), nfe.extend(n)
            feat = Features()
            torch.save(bank_feats(feat, decode_uint8(bb, torch.cat(zs))), out / "bank.pt")
        else:
            noise, y = make_pairs(*SPLITS[s])
            ref, nfe = teacher(bb, noise, y, SOLVER["batch"])
            torch.save(dict(noise=noise, label=y, ref=ref), out / f"{s}.pt")
            if a.compare:
                diffs[s] = diff_report(a.compare, s, ref)
        meta["splits"][s] = dict(n=2000 if s == "bank" else SPLITS[s][1], nfe_per_batch=nfe, mean_nfe_per_batch=sum(nfe) / len(nfe), seconds=round(time.time() - t0))
        meta_path.write_text(json.dumps(stamp(meta), indent=1))
        print(f"done {s} guidance {a.guidance} nfe/batch {sum(nfe) / len(nfe):.1f} {time.time() - t0:.0f}s", flush=True)
    if a.compare:
        (out / "compare.json").write_text(json.dumps(stamp(dict(against=a.compare, refs=diffs)), indent=1))
    meta_path.write_text(json.dumps(stamp(meta), indent=1))


if __name__ == "__main__":
    main()
