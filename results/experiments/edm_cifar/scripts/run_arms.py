"""Run arms 'name:nfe[:afs]' (name = edm_heun, a SOLVERS key, or ctl_<control name> from controls/<name>.json); FID on seeds 0..n-1; one JSON line each to results.jsonl."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--arms", required=True)
p.add_argument("--n", type=int, default=50000)
p.add_argument("--results", default=str(ec.E / "results.jsonl"))
p.add_argument("--seed-start", type=int, default=0)
p.add_argument("--batch", type=int, default=1000)
a = p.parse_args()

net = ec.load_net()
sr = f"{a.seed_start}-{a.seed_start + a.n - 1}"
for arm in a.arms.split(","):
    parts = arm.split(":")
    name, nfe = parts[0], int(parts[1])
    afs = len(parts) > 2 and parts[2] == "afs"
    if name == "edm_heun":
        assert nfe % 2 == 1
        fn, sched, code = (lambda n, x: ec.edm_heun(n, x, (nfe + 1) // 2)), "polynomial rho 7, sigma_N=0", "NVlabs/edm generate.py edm_sampler"
    elif name.startswith("ctl_"):
        try:
            ctl, fn = oc_edm.control_sampler(name[4:], nfe)
        except Exception as e:
            print(f"{arm} FAILED {e!r}", flush=True)
            continue
        sched, code = "learned log-sigma steps " + " ".join(f"{s:.4g}" for s in ctl["sigmas"]), "ours: E/scripts/design_edm.py + oc_edm.rollout"
    else:
        fn, sched, code = ec.diff_sampler(name, nfe, afs), ec.describe(name), "zju-pi/diff-sampler diff-solvers-main"
    t0 = time.time()
    try:
        imgs = ec.gen(fn, net, list(range(a.seed_start, a.seed_start + a.n)), a.batch)
        t1 = time.time()
        f = ec.fid(imgs)
    except Exception as e:
        print(f"{arm} FAILED {e!r}", flush=True)
        continue
    print(f"{arm} n={a.n} fid={f:.3f} gen_s={t1 - t0:.1f} fid_s={time.time() - t1:.1f}", flush=True)
    if name.startswith("ctl_"):
        keys = ('init', 'objective', 'budget_s', 'gpu_min_total', 'calib_n', 'teacher_nfe_per_sample', 'teacher_samples', 'val_best_raw', 'method')
        notes = f"seeds {sr} only, no min-of-3; " + ", ".join(f"{k} {ctl[k]}" for k in keys if k in ctl)
        ec.log_result(a.results, method=name, nfe=nfe, fid=f, n=a.n, seeds=sr, schedule=sched, afs=False, source="ours", code=code, notes=notes)
        continue
    ec.log_result(a.results, method=name + ("_afs" if afs else ""), nfe=nfe, fid=f, n=a.n, seeds=sr, schedule=sched, afs=afs, source="official", code=code, notes=f"seeds {sr} only, no min-of-3")
