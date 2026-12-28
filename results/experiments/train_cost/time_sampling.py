"""Wall-clock time of 50,000 samples at NFE 4 on one GPU (Directive R part B), one method per process.

python results/experiments/train_cost/time_sampling.py --model sit --control C.json --out T.json
python results/experiments/train_cost/time_sampling.py --model sit --solver unipc3 --out T.json
python results/experiments/train_cost/time_sampling.py --model edm2 --official gas --out T.json      (the official sampler behind the main table)

sample_seconds: noise, labels and the whole sampler for COUNT samples, after WARMUP untimed batches (compilation). decode_seconds: the VAE decode, the same for
every method, timed on DECODED samples and scaled to COUNT. One batch size per model for every method (SiT 125, EDM2 64)."""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
COUNT, WARMUP, DECODED, NFE = 50000, 3, 2000, 4
BATCH = dict(sit=125, edm2=64)


def official(method: str):
    """(run(index) -> latents, decode) of an EDM2 baseline through metrics_v2/score_edm2_official.py."""
    spec = importlib.util.spec_from_file_location("score_edm2_official", ROOT / "results/experiments/metrics_v2/score_edm2_official.py")
    so = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(so)
    hook, net, guide, encoder, guidance, _ = so.load(method, NFE)
    return (lambda index: so.ec.sample(hook, net, guide, index.tolist(), guidance)[0]), (lambda x: so.ec.decode(encoder, x))


def ours(model: str, control: str | None, solver: str | None):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import backbones
    from evaluate import sampler

    backbone = backbones.load(model)
    sample, nfe = sampler(backbone, control, solver, NFE)
    assert nfe == NFE
    return (lambda index: sample(*backbone.eval_inputs(index))), backbone.outputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=BATCH, required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--control")
    what.add_argument("--solver")
    what.add_argument("--official", choices=("gits", "gas"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, decode = official(args.official) if args.official else ours(args.model, args.control, args.solver)

    def clock(fn, items) -> float:
        torch.cuda.synchronize()
        start = time.time()
        for item in items:
            fn(item)
        torch.cuda.synchronize()
        return time.time() - start

    with torch.no_grad():
        batches = torch.arange(COUNT).split(BATCH[args.model])
        clock(run, batches[:WARMUP])
        seconds = clock(run, batches)
        kept = [run(b) for b in batches[:1 + DECODED // BATCH[args.model]]]
        decode(kept[0])
        n = sum(len(x) for x in kept)
        decode_seconds = clock(decode, kept) * COUNT / n
    sys.path.insert(0, str(ROOT / "src"))
    from provenance import stamp

    result = dict(model=args.model, nfe=NFE, control=args.control, solver=args.solver, official=args.official, n=COUNT, batch=BATCH[args.model], sample_seconds=round(seconds, 1),
                  decode_seconds=round(decode_seconds, 1), decode_timed_on=n, gpu=torch.cuda.get_device_name(), plain_name="wall-clock time of 50,000 samples", registry_row="none")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps(result))
