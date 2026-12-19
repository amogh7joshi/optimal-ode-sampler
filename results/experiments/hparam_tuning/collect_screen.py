"""Directive H Stage A readout (CPU): per setting and NFE the mean and seed spread of FID-10k (validation noise), held-out MMD, the
gradient-to-floor ratio at the end and the training GPU time; the paired change against the default and the picks by rules.md.
Writes screen/hparam_screen.csv (tracker dataset) and screen/picks.json. python results/experiments/hparam_tuning/collect_screen.py"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, OLD = M / "hparam_tuning/screen", M / "converged_reruns"
NFES, SEEDS = (4, 6), (123, 124)
S2, S4, AFS = "s2_freeendpoint", "s4", "s2_afs"
# factor -> {setting label: (arm, setting in the file name, EMA suffix)}; the default belongs to every factor
FACTORS = {
    "batch size": {"64": (S2, "batch64", ""), "128": (S2, "batch128", "")},
    "learning rate": {"0.5x": (S2, "lr0.5x", ""), "2x": (S2, "lr2x", "")},
    "schedule": {"warmup + cosine": (S2, "cosine", "")},
    "Adam beta2": {"0.99": (S2, "beta2_0.99", "")},
    "gradient clipping": {"on (median of last 100 norms)": (S2, "clip", "")},
    "bank size M": {"5000": (S2, "bank5000", ""), "10000": (S2, "bank10000", "")},
    "EMA decay": {"0.8": (S2, "default", "_ema0.8"), "0.99": (S2, "default", "_ema0.99")},
    "learning rate (S4)": {"0.5x": (S4, "lr0.5x", ""), "2x": (S4, "lr2x", "")},
    "learning rate (S2 + AFS)": {"0.5x": (AFS, "lr0.5x", ""), "2x": (AFS, "lr2x", "")},
}
DEFAULTS = {S2: "all defaults (batch 32; 1x; constant; beta2 0.999; no clipping; M 2000; EMA 0.95)", S4: "1x (converged_reruns)", AFS: "1x (converged_reruns)"}
MEASURES = ("fid10k", "heldout_mmd_new", "heldout_mmd", "grad_floor", "train_gpu_s")


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def run(arm, setting, suffix, nfe, seed, reused=False):
    """Measures of one run, or None while a file is missing."""
    if reused:
        name = f"sit_{nfe}steps_mmd_{arm}_seed{seed}"
        c, s = read(OLD / f"controls/{name}.json"), read(OLD / f"scores/{name}_val10k.json")
    else:
        name = f"sit_{nfe}steps_mmd_{arm}_{setting}_seed{seed}{suffix}"
        c, s = read(E / f"controls/{name}.json"), read(E / f"scores/{name}_val10k.json")
    h = read(E / f"heldout/{name}.json")
    if not (c and s and h):
        return None
    assert c["steps"] * c["batch"] == 48000 and c["timing"]["processes_on_gpu"] in (1, None), name
    return dict(fid10k=s["fid"], heldout_mmd_new=h["heldout_mmd_new"], heldout_mmd=h["heldout_mmd"], train_gpu_s=c["timing"]["train_gpu_seconds"],
                grad_floor=c["grad_floor"]["ratio"] if "grad_floor" in c else None)


def change(runs, base, key):
    """Mean and z of the paired relative change over the (NFE, seed) cells."""
    d = [runs[k][key] / base[k][key] - 1 for k in base]
    return st.mean(d), st.mean(d) / (st.stdev(d) / len(d) ** 0.5)


cells, missing = [(n, s) for n in NFES for s in SEEDS], []
rows, picks = [], {}


def gather(arm, setting, suffix="", reused=False):
    got = {k: run(arm, setting, suffix, *k, reused) for k in cells}
    missing.extend(f"{arm}_{setting}{suffix} N{k[0]} s{k[1]}" for k, v in got.items() if v is None)
    return got if all(got.values()) else None


def add(factor, label, arm, runs, base, verdict):
    for n in NFES:
        g = [runs[(n, s)] for s in SEEDS]
        row = dict(factor=factor, setting=label, solver={S2: "S2", S4: "S4", AFS: "S2 + AFS"}[arm], nfe=n, seeds=len(g), verdict=verdict)
        for k in MEASURES:
            v = [x[k] for x in g]
            if None not in v:
                row[k], row[k + "_sd"] = st.mean(v), st.stdev(v)
        row["fid10k_seeds"] = " / ".join(f"{x['fid10k']:.2f}" for x in g)
        b = st.mean(base[(n, s)]["fid10k"] for s in SEEDS)
        row["fid10k_change_pct"] = 100 * (row["fid10k"] / b - 1)
        row["heldout_mmd_change_pct"] = 100 * (row["heldout_mmd_new"] / st.mean(base[(n, s)]["heldout_mmd_new"] for s in SEEDS) - 1)
        row["blow_ups"] = sum(x["fid10k"] > 1.5 * b for x in g)
        rows.append(row)


bases = {S2: gather(S2, "default"), S4: gather(S4, "", reused=True), AFS: gather(AFS, "", reused=True)}
for arm, base in bases.items():
    if base:
        add("default" if arm == S2 else f"learning rate ({'S4' if arm == S4 else 'S2 + AFS'})", DEFAULTS[arm], arm, base, base, "default")
for factor, settings in FACTORS.items():
    best = None
    for label, (arm, setting, suffix) in settings.items():
        runs, base = gather(arm, setting, suffix), bases[arm]
        if not (runs and base):
            continue
        (df, zf), (dm, zm) = change(runs, base, "fid10k"), change(runs, base, "heldout_mmd_new")
        improves = df < 0 and dm < 0
        add(factor, label, arm, runs, base, "improves" if improves else "no")
        entry = dict(setting=label, d_fid=df, z_fid=zf, d_mmd=dm, z_mmd=zm, improves=improves, within_noise=abs(zf) < 2)
        picks.setdefault(factor, dict(tested=[]))["tested"].append(entry)
        if improves and (best is None or df < best["d_fid"]):
            best = entry
    if factor in picks:
        picks[factor]["pick"] = best["setting"] if best else "default"
        for r in rows:
            if best and r["factor"] == factor and r["setting"] == best["setting"]:
                r["verdict"] = "picked"
old = gather(S2, "", reused=True)
repeat = None if not (old and bases[S2]) else {f"N{n} seed {s}": [old[(n, s)]["fid10k"], bases[S2][(n, s)]["fid10k"]] for n, s in cells}
(E / "picks.json").write_text(json.dumps(stamp(dict(picks=picks, missing=missing, default_repeat_fid10k=repeat)), indent=1))
keys = ["factor", "setting", "solver", "nfe", "seeds", "verdict"] + [x for k in MEASURES for x in (k, k + "_sd")] + ["fid10k_seeds", "fid10k_change_pct", "heldout_mmd_change_pct", "blow_ups"]
with open(E / "hparam_screen.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print(f"{r['factor']:26s}{r['setting'][:32]:34s}{r['solver']:9s}N{r['nfe']} FID10k {r['fid10k']:6.2f} ({r['fid10k_seeds']}) {r['fid10k_change_pct']:+5.1f}%  MMD {r['heldout_mmd_new']:.2e}±{r['heldout_mmd_new_sd']:.0e} "
          f"{r['heldout_mmd_change_pct']:+5.1f}%  g/floor {r.get('grad_floor', float('nan')):5.2f}  {r['train_gpu_s'] / 60:4.0f} min  {r['verdict']}")
for f, p in picks.items():
    print(f, "->", p["pick"], [f"{t['setting']}: FID {100 * t['d_fid']:+.1f}% (z {t['z_fid']:+.1f}) MMD {100 * t['d_mmd']:+.1f}% (z {t['z_mmd']:+.1f})" for t in p["tested"]])
print("default repeat (converged_reruns vs this screen)", repeat, "\nmissing", len(missing), missing[:5])
