"""Directive R2 step 1: network evaluations per sample while SAMPLING, for every arm at NFE 3, 4, 5, 6 on SiT and EDM2, and what the
analytical first step writes.

Counting: every frozen network (SiT: net; EDM2: main net and guiding net) is wrapped, and each forward adds its batch size to the count
of the noise level it was called at. Samples come from scripts/evaluate.py's sampler() on a control JSON, i.e. the path that produced the
scores. One guided evaluation per sample = 2 network passes (SiT: conditional + unconditional in one doubled batch; EDM2: main + guiding
net). Controls: the trained ones of converged_reruns where they exist (seed 123), else the arm's untrained start from scripts/train.py's own
constructors (same structure; NFE 3 and 5 are re-counted on the trained controls after step 2: --trained).
First step: D_0 = afs_denoise(u_0, a_0) on u_0 = a_0 z, compared with zero, with the data mean (mean teacher latent) and with the
network's own D(u_0, a_0), and the same call with a different class label."""
import argparse
import json
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import relaxations  # noqa: E402
import relaxed_guidance  # noqa: E402
import tableau  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
ARMS = ("s2_freeendpoint", "s4", "relaxedguidance", "s2_afs", "s2_afs_consistency")
BATCH = 4


class Counted(torch.nn.Module):
    def __init__(self, net, name, log):
        super().__init__()
        self.net, self.name_, self.log = net, name, log

    def forward(self, x, t, *a, **k):
        self.log.append((self.name_, len(x), float(torch.as_tensor(t).flatten()[0])))
        return self.net(x, t, *a, **k)


def start_control(path, backbone, model, nfe, arm):
    meta = dict(model=model, nfe=nfe)
    if arm in ("s2_freeendpoint", "s4"):
        control_spaces.save(path, control_spaces.euler("S2_full_history" if arm[1] == "2" else "S4_unrestricted_causal", backbone, nfe), **meta)
    elif arm == "relaxedguidance":
        relaxed_guidance.save(path, relaxed_guidance.RelaxedGuidance.euler(backbone, nfe), **meta)
    elif arm == "s2_afs":
        tableau.save(path, *(torch.as_tensor(v) for v in tableau.ddim(backbone.grid(nfe + 1))), afs=True, **meta)
    else:
        tableau.save(path, **relaxations.RelaxedTableau.euler(backbone, nfe, ("consistency",), afs=True).saved(), afs=True, **meta)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trained", action="store_true", help="only trained controls; fail if one is missing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    b = backbones.load(args.model, fast=False)
    log, nets = [], ["net"] if args.model == "sit" else ["net", "guide"]
    for n in nets:
        setattr(b, n, Counted(getattr(b, n), n, log))
    d = b.split("test")
    z, y = d["noise"][:BATCH], d["label"][:BATCH]
    rows, ok = [], True
    for nfe in (3, 4, 5, 6):
        for arm in ARMS:
            path, kind = E / f"converged_reruns/controls/{args.model}_{nfe}steps_mmd_{arm}_seed123.json", "trained"
            if not path.exists():
                assert not args.trained, path
                path, kind = Path(tempfile.mkdtemp()) / "c.json", "untrained start"
                start_control(path, b, args.model, nfe, arm)
            fn, nominal = sampler(b, str(path), None, None)
            log.clear()
            x = fn(z, y)
            passes = sum(m for _, m, _ in log) / BATCH
            by_level = OrderedDict()
            for n, m, t in log:
                by_level[round(t, 5)] = by_level.get(round(t, 5), 0) + m / BATCH
            r = dict(model=args.model, nfe=nfe, arm=arm, control=kind, network_passes_per_sample=passes, guided_evaluations_per_sample=passes / 2,
                     sampler_reports=nominal, stages=len(by_level), passes_at_each_level=by_level, finite=bool(x.isfinite().all()))
            r["equals_nominal"] = r["guided_evaluations_per_sample"] == nfe == nominal and all(v == 2 for v in by_level.values())
            ok &= r["equals_nominal"]
            rows.append(r)
            print(args.model, nfe, arm, kind, "guided evals", r["guided_evaluations_per_sample"], "levels", list(by_level), "OK" if r["equals_nominal"] else "MISMATCH", flush=True)
    # what the analytical first step writes
    a0 = torch.tensor(float(b.a0), device=z.device)
    z, y = d["noise"][:64], d["label"][:64]
    u0, mean = a0 * z, d["ref"].mean(0)
    D = tableau.afs_denoise(u0.double(), a0.double())
    rms = lambda v: float(v.double().square().mean().sqrt())  # noqa: E731
    net = torch.cat([b.denoise(u0[i:i + 4], a0, y[i:i + 4]) for i in range(0, 64, 4)])
    other = torch.cat([b.denoise(u0[i:i + 4], a0, (y[i:i + 4] + 500) % 1000) for i in range(0, 64, 4)])
    first = dict(a0=float(a0), formula="D_0 = u_0 (1 - a_0 / sqrt(1 + a_0^2)), u_0 = a_0 z  ->  about z / (2 a_0)", rms_D0=rms(D), rms_D0_minus_z_over_2a0=rms(D - z.double() / (2 * a0)),
                 rms_D0_fp32_as_run=rms(tableau.afs_denoise(u0, a0)), rms_data=rms(d["ref"]), rms_data_mean=rms(mean), rms_network_D0=rms(net),
                 rms_network_D0_change_of_class=rms(net - other), afs_takes_class_label=False)
    print(json.dumps(first, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(dict(rows=rows, all_equal_nominal=ok, first_step=first, definitions=__doc__)), indent=1))
    print("ALL EQUAL NOMINAL:", ok)


if __name__ == "__main__":
    main()
