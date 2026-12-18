"""EDM2-S learned baselines of Table 1 (GITS, LD3, AMED, GS, GAS): the official samplers and trained files behind the table's FID-50k,
sampled exactly as then (edm2_img512/scripts: seeds 0-49999, batch 32 or 64) and scored by src/metrics.py.

python results/experiments/metrics_v2/score_edm2_official.py --method gas --out SCORES.json [--count 50000]
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
sys.path.insert(0, str(ROOT / "results/experiments/edm2_img512/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import torch

import edm2_common as ec
import solvers_edm2 as se

FILES = dict(gits="edm2_img512/gits/dp.json", ld3="edm2_img512/learned/ld3_A_N4/best_v2.pt", amed="edm2_img512/learned/amed2_A_N4.pt",
             gs="edm2_img512/gas/gs_A_N4.pt", gas="edm2_img512/gas/gas_A_N4.pt")


def load(method: str, nfe: int) -> tuple:
    """(sampler hook, net, guiding net, encoder, guidance, batch)"""
    if method in ("gs", "gas"):
        import gas_edm2

        ctx = gas_edm2.oc.load_ctx(dino=False)
        return gas_edm2.student_hook(gas_edm2.load_student(ctx, f"{method}_A_N{nfe}")), ctx["net"], ctx["gnet"], ctx["encoder"], ctx["w"], 64
    if method == "gits":
        hook = se.make_hook("gits_ipndm", nfe)
    else:
        import learned_edm2

        hook = learned_edm2.get_hook({"ld3": "ld3", "amed": "amed2"}[method], "A", nfe)
    return hook, *ec.load_nets(se.PRESET), 32


@torch.no_grad()
def main(method: str, count: int, out: str, nfe: int = 4) -> None:
    start = time.time()
    hook, net, guide, encoder, guidance, batch = load(method, nfe)
    from metrics import ImageScorer  # after the official code: its module names win
    from provenance import stamp

    scorer = ImageScorer(SimpleNamespace(references=ROOT / "data/references/imagenet512"))
    for seeds in torch.arange(count).split(batch):
        latents, labels = ec.sample(hook, net, guide, seeds.tolist(), guidance)
        scorer.update(ec.decode(encoder, latents), labels.argmax(1))
    result = dict(model="edm2", nfe=nfe, method=method, control=f"results/experiments/{FILES[method]}", guidance=guidance, **scorer.result(),
                  **scorer.save_classes(out), seconds=round(time.time() - start))
    Path(out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=FILES, required=True)
    ap.add_argument("--count", type=int, default=50000)
    ap.add_argument("--out", required=True)
    main(**vars(ap.parse_args()))
