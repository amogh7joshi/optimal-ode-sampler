"""Full Section 3.3 guidance table (SiT-XL/2, NFE 4), every row on one definition. Run from the repo root.

python results/experiments/cfg_baselines/transfer_v2/collect.py [--dss-guided DIR] [--ld3 DIR]

Per method and training scale: FID-50k and FD-DINOv2 at evaluation CFG 1.0 / 1.375 / 2.0 (standard 50k eval noise, 50 per class,
ADM evaluator), mean ± SE over training seeds. Two derived quantities, both seed-paired:
  training transfer (evaluation fixed):  T(2.0)  = FID(trained 1.375, eval 2.0)  − FID(trained 2.0, eval 2.0)
                                         T(1.375)= FID(trained 2.0, eval 1.375)  − FID(trained 1.375, eval 1.375)
  evaluation sensitivity (sampler fixed): S(g)   = FID(trained t, eval g) − FID(trained t, eval 1.375), for each training scale t
Only T isolates transfer; S mostly measures how guidance flatters a 4-step sampler and is shown so every method is on the same footing.
Missing cells stay empty (never imputed). Writes transfer_v2/table.md and transfer_v2/cfg_transfer_v2.csv (stamped).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from provenance import code_commit  # noqa: E402

E = ROOT / "results/experiments/cfg_baselines"
EV = ("1.0", "1.375", "2.0")
p_ = lambda g: g.replace(".", "p")  # noqa: E731


def score(p):
    p = Path(p)
    if not p.exists():
        return math.nan, math.nan
    d = json.loads(p.read_text())
    return d.get("fid", math.nan), d.get("fd_dinov2", math.nan)


def sources(a):
    """method -> (label, version note, {train: {seed: {eval: path}}})"""
    ours = {t: {s: {g: (E / "step3/scores" if g in ("1.25", "1.5", "1.75") else ROOT / "results/experiments/cfg_ablation/scores") / f"g{t}_N4_mmd_free_s{s}_at{g}.json"
                    for g in EV} for s in (123, 124, 125)} for t in ("1.375", "2.0")}
    dss_own = {"1.0 (unguided, official trainer)": {0: {"1.0": E / "transfer/dss_unguided_official_4steps_seed0_eval1p0.json",
                                                        "1.375": E / "transfer/dss_unguided_official_4steps_seed0_eval1p375.json",
                                                        "2.0": E / "step1/scores/sit_dss_official_n4_s0_50k.json"}}}
    gd = (ROOT / a.dss_guided) if a.dss_guided else E / "step2"
    ld = (ROOT / a.ld3) if a.ld3 else E / "step2"
    adapter = lambda d, m: {t: {s: {g: d / f"sitcfg{p_(t)}_4steps_{m}_adapter_seed{s}_eval{p_(g)}.json" for g in EV} for s in (123, 124, 125)}  # noqa: E731
                            for t in ("1.375", "2.0")}
    adapter_v2 = lambda d: {t: {s: {g: d / f"sitcfg{p_(t)}_4steps_dssv2_seed{s}_eval{p_(g)}.json" for g in EV} for s in (123, 124, 125)} for t in ("1.375", "2.0")}  # noqa: E731
    return [("ours", "Ours (MMD, paper solver, free endpoint)", "current src space path", ours),
            ("dss_own", "DSS, own recipe (official trainer, unguided)", "sit_xl2/grid/dss checkpoint, exact tableau conversion; 1 seed", dss_own),
            ("dss_guided", "DSS, guided training (not the DSS recipe)", f"src adapter, LB_DSS_RECIPE=paper (dss_paper_v2), {gd.relative_to(ROOT)}", adapter_v2(gd)),
            ("ld3", "LD3", f"src adapter, {ld.relative_to(ROOT)}", adapter(ld, "ld3"))]


def ms(v):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return math.nan, math.nan, 0
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) / math.sqrt(len(v)) if len(v) > 1 else math.nan), len(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dss-guided")
    ap.add_argument("--ld3")
    ap.add_argument("--exclude", default="", help="comma-separated method keys to leave out (e.g. ld3 if it failed its checks)")
    a = ap.parse_args()
    rows, cc = [], code_commit()["code_commit"]
    for key, label, version, tree in sources(a):
        if key in a.exclude.split(","):
            continue
        fids = {t: {s: {g: score(p)[0] for g, p in ev.items()} for s, ev in seeds.items()} for t, seeds in tree.items()}
        fds = {t: {s: {g: score(p)[1] for g, p in ev.items()} for s, ev in seeds.items()} for t, seeds in tree.items()}
        for t in tree:
            r = dict(key=f"{key}|{t}", method=key, label=label, version=version, train_cfg=t, n_seeds=len(tree[t]))
            for g in EV:
                r[f"fid_eval{g}"], r[f"fid_eval{g}_se"], r[f"fid_eval{g}_n"] = ms([fids[t][s][g] for s in tree[t]])
                r[f"fd_eval{g}"], r[f"fd_eval{g}_se"], _ = ms([fds[t][s][g] for s in tree[t]])
                if g != "1.375":
                    r[f"S_eval{g}"], r[f"S_eval{g}_se"], _ = ms([fids[t][s][g] - fids[t][s]["1.375"] for s in tree[t]])
            if t == "1.375" and "2.0" in tree:
                for g, (x, y) in (("2.0", ("1.375", "2.0")), ("1.375", ("2.0", "1.375"))):
                    r[f"T_eval{g}"], r[f"T_eval{g}_se"], _ = ms([fids[x][s][g] - fids[y][s][g] for s in tree[t]])
            rows.append(r)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("key", "method", "label", "version", "train_cfg", "n_seeds"), k))
    with open(E / "transfer_v2/cfg_transfer_v2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols + ["code_commit"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: ("" if isinstance(r.get(k), float) and math.isnan(r[k]) else (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, ""))) for k in cols}, "code_commit": cc})
    f = lambda m, se: "—" if math.isnan(m) else (f"{m:.2f} ± {se:.2f}" if not math.isnan(se) else f"{m:.2f} (1 seed)")  # noqa: E731
    md = ["# Section 3.3 guidance table (SiT-XL/2, NFE 4) — prepared, not yet approved for the paper", "", f"code_commit {cc}", "",
          "FID-50k (FD-DINOv2 in the csv), mean ± SE over training seeds; 50k samples, 50 per class, ADM evaluator and reference.", "",
          "| method | trained at | eval 1.0 | eval 1.375 | eval 2.0 | T at eval 2.0 | T at eval 1.375 | S(2.0) | S(1.0) | seeds |", "|---" * 10 + "|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['train_cfg']} | " + " | ".join(f(r[f'fid_eval{g}'], r[f'fid_eval{g}_se']) for g in EV) + " | "
                  + " | ".join(f(r.get(k, math.nan), r.get(k + '_se', math.nan)) for k in ("T_eval2.0", "T_eval1.375", "S_eval2.0", "S_eval1.0")) + f" | {r['n_seeds']} |")
    md += ["", "T = training transfer with the evaluation scale fixed (isolates transfer). S = change when the same sampler is evaluated at another scale",
           "(mostly the guidance effect on a 4-step sampler; the same for every method). Missing cells were not run; nothing is imputed."]
    (E / "transfer_v2/table.md").write_text("\n".join(md))
    print("\n".join(md))
