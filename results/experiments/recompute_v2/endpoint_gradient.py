"""Recompute item 1 (rules.md): dJ/dsigma_N of the held-out MMD of the recipe_v2 S2 samplers, no training. Points per seed:
learned = the free-endpoint sampler as trained; moved = the same sampler with only sigma_N set to the conventional value (S2 direction, src/endpoint.py);
trained_fixed = the sampler trained with that value fixed (NFE 4 and 6 only). First 512 test noises; SE over 16 disjoint batches of 32.
python endpoint_gradient.py --model sit --nfe 4   -> endpoint/<model>_<nfe>.json"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
CONVENTIONAL = dict(sit=1e-5, edm2=0.002)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=CONVENTIONAL, required=True)
    ap.add_argument("--nfe", type=int, required=True)
    args = ap.parse_args()
    bb, rows = backbones.load(args.model), []
    for seed in (123, 124, 125):
        path = lambda arm: M / f"recipe_v2/controls/{args.model}_{args.nfe}steps_mmd_s2_{arm}_seed{seed}.json"  # noqa: E731, B023
        learned = json.loads(path("freeendpoint").read_text())
        a, B, s = endpoint.control_tableau(learned, bb.device)
        a2, B2 = endpoint.moved(a, B, endpoint.directions(a, B)["S2"], CONVENTIONAL[args.model])
        points = dict(learned=learned, moved=dict(a=a2.tolist(), B=B2.tolist(), s=s.tolist()))
        if path("fixedendpoint").exists():
            points["trained_fixed"] = json.loads(path("fixedendpoint").read_text())
        for name, saved in points.items():
            r = endpoint.sensitivity(bb, saved, n=512, chunk=bb.train_batch, batch_size=32)
            rows.append(dict(model=args.model, nfe=args.nfe, seed=seed, point=name, learned_sigma_N=float(a[-1]), conventional_sigma_N=CONVENTIONAL[args.model], **r))
            print(seed, name, f"sigma {r['sigma_N']:.3g} J {r['J']:.3g} dJ/dsigma {r['S2']['dJ_dsigma_N']:+.3g} dJ/dt {r['S2']['dJ_dt_N']:+.3g} SE {r['batch']['dJ_dt_N_se']:.2g}", flush=True)
    (M / f"recompute_v2/endpoint/{args.model}_{args.nfe}.json").write_text(json.dumps(stamp(dict(rows=rows, plain_name="endpoint gradient at the S2 samplers", registry_row="none")), indent=1))
