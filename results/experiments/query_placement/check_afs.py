"""I0c of Directive I: do query placements reproduce the trained S2 + AFS samplers? No training. Per recipe_v2 S2 + AFS checkpoint, 1,000 test noises, fp64
coefficients, precise path:
  exact       query placement at AFS's (tau, c) with AFS's weights and slack (row sums as AFS leaves them, and its tiny extra noise term)
  family      query_place = fixed: the same with S2's row sums restored (query_placement.drop_slack), i.e. "all later steps unchanged"
  slack_only  AFS's weights and slack, but the first call at S2's place (tau = a_0, c = 1)
against S2 + AFS: relative RMS difference = rms(x - x_afs) / rms(x_afs), and the held-out MMD of each. Also: query_place = off is S2 bit for bit.
python check_afs.py --model sit|edm2 --nfes 3 4   -> query_check_<model>_<nfes>.json"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import query_placement as qp  # noqa: E402
import tableau  # noqa: E402
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
OUT = M / "query_placement"


@torch.no_grad()
def main(model: str, nfes: list[int], count: int) -> None:
    bb = backbones.load(model, fast=False)
    data, cost, bank = bb.split("test"), bb.cost(), torch.load(bb.data / "bank.pt").to(bb.device).double()
    batches = [(z, y) for z, y in zip(data["noise"][:count].split(bb.sample_batch), data["label"][:count].split(bb.sample_batch))]
    f = lambda v: v.to(torch.float32)  # noqa: E731

    def run(a, B, end, s=None, query=None, afs=False):
        out = [bb.sample_from(tableau.rollout(lambda u, l, y=y: bb.denoise(u, l, y), z, f(a), f(B), s=None if s is None else f(s), afs=afs,
                                              query=None if query is None else tuple(map(f, query))), f(end)) for z, y in batches]
        x = torch.cat(out)
        return x, float(cost.mmd(cost.features(bb, x).double(), bank))

    rows = []
    for n in nfes:
        for seed in (123, 124, 125):
            saved = json.loads((M / f"recipe_v2/controls/{model}_{n}steps_mmd_s2_afs_seed{seed}.json").read_text())
            assert saved["afs"] and saved["recipe"]["lr_scale"] == 1
            a, B = (torch.tensor(saved[k], dtype=torch.float64, device=bb.device) for k in ("a", "B"))
            m = qp.from_afs(a, B)
            x, ref = run(a, B, a[-1], afs=True)
            row = dict(model=model, nfe=n, seed=seed, tau=float(m["tau"]), c=float(m["c"]), level_next=float(m["levels"][1]), eps=float(m["eps"]),
                       tau_in_range=bool(m["levels"][1] <= m["tau"] <= a[0]), slack=m["slack"][1:].tolist(), mmd_afs=ref)
            q, dropped = (m["C"], m["tau"]), qp.drop_slack(m)
            variants = dict(exact=(m["noise"], m["weights"], q), family=(m["levels"], dropped, q), slack_only=(m["noise"], m["weights"], None))
            for name, (noise, W, query) in variants.items():
                v, J = run(noise, W, m["levels"][-1], s=m["levels"], query=query)
                row[f"rel_rms_{name}"], row[f"mmd_{name}"] = float((v - x).square().mean().sqrt() / x.square().mean().sqrt()), J
            base = json.loads((M / f"recipe_v2/heldout/{model}_{n}steps_mmd_s2_freeendpoint_seed{seed}.json").read_text())
            row["mmd_s2"] = base["heldout_mmd"]
            if seed == 123:
                s2 = control_spaces.euler("S2_full_history", bb, n)
                z, y = batches[0][0][:8], batches[0][1][:8]
                want = s2.generate(bb, z, y)
                row["off_equals_s2"] = bool(torch.equal(qp.QueryPlaced(s2, "off").generate(bb, z, y), want))
                learned = qp.QueryPlaced(s2, "learned").generate(bb, z, y)
                row["learned_start_rel_rms"] = float((learned - want).square().mean().sqrt() / want.square().mean().sqrt())
            rows.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"query_check_{model}_{'-'.join(map(str, nfes))}.json").write_text(json.dumps(stamp(dict(rows=rows, count=count, plain_name="query placement against S2 + AFS", registry_row="none")), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nfes", nargs="+", type=int, required=True)
    ap.add_argument("--count", type=int, default=1000)
    main(**vars(ap.parse_args()))
