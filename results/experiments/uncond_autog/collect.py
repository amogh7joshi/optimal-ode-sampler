"""Directive J tracker dataset uncond_autog (CPU): one row per method x NFE x seed, then the mean and sample sd of each cell.

python results/experiments/uncond_autog/collect.py               # writes tracker/uncond_autog.csv in the main checkout
python results/experiments/uncond_autog/collect.py --register    # also appends the cells not yet in docs/REGISTRY.csv
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import collect_ours

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = M / "results/experiments/uncond_autog"
METRICS = dict(fid="fid50k", fd_dinov2="fd_dinov2", precision="precision", recall="recall", inception_score="inception_score")
DIGITS = dict(fid=3, fd_dinov2=2, precision=4, recall=4, inception_score=2)
METHOD = "Published sampler (Heun)"
NAMES = dict(heldout="held-out MMD", fid="FID-50k", fd_dinov2="FD-DINOv2", precision="precision (Inception, k = 3)", recall="recall (Inception, k = 3)", inception_score="Inception Score (10 splits)")


def published() -> list[dict]:
    rows = []
    for f in sorted((E / "scores").glob("edm2uncondautog_63calls_published_set*_50k.json")):
        d = json.loads(f.read_text())
        assert d["n"] == 50000 and d["nfe"] == 63 and not d["code_dirty"], f
        first = d.get("start_index", 0)
        rows.append(dict(key=f"published_63_{first // 50000}", method=METHOD, nfe=63, seed=f"{first}-{first + 49999}", kind="ceiling",
                         **{c: round(d[k], 6) for k, c in METRICS.items()}, source=f.name, code_commit=d["code_commit"][:7]))
    return rows


SOLVERS = dict(euler="Euler", ipndm="iPNDM", dpmpp3m="DPM-Solver++(3M)", unipc3="UniPC-3")


def solvers() -> list[dict]:
    """J2: one 50k run per training-free solver and NFE, on the noise of the ceiling's first set."""
    rows = []
    for n in (3, 4, 5, 6):
        for s, label in SOLVERS.items():
            f = E / f"scores/edm2uncondautog_{n}steps_{s}_50k.json"
            d = json.loads(f.read_text())
            assert d["n"] == 50000 and d["nfe"] == n and d["solver"] == s and not d["code_dirty"], f
            rows.append(dict(key=f"{s}_{n}", method=label, nfe=n, seed="0-49999", kind="solver", **{c: round(d[k], 6) for k, c in METRICS.items()},
                             n_seeds=1, source=f.name, code_commit=d["code_commit"][:7]))
    return rows


def checks() -> list[dict]:
    """J1b (kind = check): the unconditional solvers and the published sampler at more calls (50k), the same solver code on conditional EDM2 (10k; 50k at
    6 calls) next to the main benchmark's FID-50k of the cell."""
    label = lambda s: SOLVERS.get(s, METHOD)  # noqa: E731
    bench = {(r["method_key"], int(r["nfe"])): float(r["value"]) for r in csv.DictReader(open(M / "results/experiments/recipe_v2/tracker/main_benchmark_v2.csv"))
             if r["model_key"] == "edm2" and r["metric"] == "fid50k" and r["method_key"] in SOLVERS and r["value"]}
    cells = [(s, n, 50000, None, E / f"scores/edm2uncondautog_{n}steps_{s}_50k.json") for n in (8, 16, 32) for s in ("dpmpp3m", "unipc3")]
    cells += [("published", n, 50000, None, E / f"scores/edm2uncondautog_{n}calls_published_50k.json") for n in (15, 31)]
    cells += [(s, n, c, bench[s, n], E / f"check/edm2_{n}steps_{s}_{c // 1000}k.json") for n, c in ((4, 10000), (6, 10000), (6, 50000)) for s in ("dpmpp3m", "unipc3")]
    rows = []
    for s, n, count, ref, f in cells:
        d = json.loads(f.read_text())
        assert d["n"] == count and d["nfe"] == n and not d["code_dirty"] and d["model"] == ("edm2" if ref else "edm2_uncond_autog") and d["code_commit"].startswith("a614d51"), f
        rows.append(dict(key=f"check_{'cond_' if ref else ''}{s}_{n}_{count // 1000}k", method=label(s), nfe=n, seed=f"0-{count - 1}", kind="check", model="conditional EDM2-S" if ref else "",
                         samples=count, **{c: round(d[k], 6) for k, c in METRICS.items()}, benchmark_fid50k=ref or "",
                         difference_percent=round(100 * (d["fid"] / ref - 1), 2) if ref else "", n_seeds=1, source=f"{f.parent.name}/{f.name}", code_commit=d["code_commit"][:7]))
    return rows


LEARNED = dict(gas="GAS", gs="GS", amed="AMED", ld3="LD3", dss="DSS", gits="GITS")
FAILED = {("gs", 5), ("gs", 6)}  # loss stuck at the 3-call level from step ~1,000


def learned() -> list[dict]:
    """J4: one run per learned baseline and NFE, its official recipe on this model."""
    rows = []
    for n in (3, 4, 5, 6):
        for s, label in LEARNED.items():
            name = f"edm2uncondautog_{n}steps_{s}_official_seed0"
            d, c = json.loads((E / f"scores/{name}_50k.json").read_text()), json.loads((E / f"controls/{name}.json").read_text())
            assert d["n"] == 50000 and d["nfe"] == n and c["method"] == s and c["steps"] is None and "H100" in c["timing"]["gpu"] and not d["code_dirty"] and not c["code_dirty"], name
            rows.append(dict(key=f"{s}_{n}", method=label, nfe=n, seed="0", kind="learned_baseline", **{v: round(d[k], 6) for k, v in METRICS.items()}, train_gpu_s=c["timing"]["train_gpu_seconds"],
                             gpu=c["timing"]["gpu"], note="training did not converge" if (s, n) in FAILED else "", n_seeds=1, source=f"{name}_50k.json", code_commit=d["code_commit"][:7]))
    return rows


def teachers() -> list[dict]:
    out = []
    for f, label, n in (("20calls_teachergas", "UniPC-20, teacher of GAS and GS", 20), ("100calls_teacherdss", "Euler-100 on flow time, teacher of DSS", 100)):
        d = json.loads((E / f"scores/edm2uncondautog_{f}_50k.json").read_text())
        assert d["n"] == 50000 and not d["code_dirty"], f
        out.append(dict(key=f"teacher_{n}", method=label, nfe=n, seed="0-49999", kind="teacher", **{v: round(d[k], 6) for k, v in METRICS.items()}, n_seeds=1, source=f"edm2uncondautog_{f}_50k.json", code_commit=d["code_commit"][:7]))
    return out


def ours() -> list[tuple[dict, list[dict]]]:
    return [(m, runs) for runs, m in collect_ours.cells().values()]


def mean(rows: list[dict]) -> dict:
    r = rows[0]
    out = dict(key=f"{r['key'].rsplit('_', 1)[0]}_mean", method=r["method"], nfe=r["nfe"], seed="mean", kind=r["kind"], n_seeds=len(rows))
    for c in METRICS.values():
        out[c], out[c + "_sd"] = round(st.mean(x[c] for x in rows), 6), round(st.stdev(x[c] for x in rows), 6)
    return out


def register(cells: list[tuple[dict, list[dict]]]) -> None:
    """cells: (reported row, the runs behind it). One registry row per metric; cells already registered (same NFE and method) are skipped."""
    path, feeds = M / "docs/REGISTRY.csv", "tracker uncond_autog (section exp-uncond-autog)"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        old, fields = list(reader), reader.fieldnames
    have = {r["plain_name"] for r in old if r["feeds"] == feeds}
    row_id, new = max(int(r["row_id"][1:]) for r in old), []
    for m, runs in cells:
        kind, count = m["kind"], m.get("samples", 50000)
        conditional = bool(m.get("model"))
        for k, c in (METRICS | (dict(heldout="heldout_mmd") if kind == "ours" else {})).items():
            metric = NAMES[k] if count == 50000 else NAMES[k].replace("50k", "10k")
            name = f"{m['method']}, {m['nfe']} calls, {'conditional EDM2-S, solver-code check' if conditional else 'unconditional autoguided EDM2-S'}{f', {count // 1000}k samples' if count != 50000 else ''} [{metric}]"
            if name in have or (kind == "ceiling" and any("published 63-call" in h for h in have)):
                continue
            note = {"ceiling": "seeds = three noise sets, no training", "solver": "one run, noise seeds 0-49999, no training", "check": "one run, solver check (Directive J1b)",
                    "learned_baseline": "official recipe, one run, seed 0" + ("; " + m["note"] if m.get("note") else ""), "teacher": "teacher of a learned baseline, sampled on this model", "ours": "recipe_v2; training seeds 123-125 share one pool of 1,000 calibration noises"}[kind]
            row_id += 1
            new.append(dict(row_id=f"R{row_id:04d}", plain_name=name, claim="benchmark", feeds=feeds,
                            model="EDM2-S · ImageNet-512 · autoguidance 1.4" if conditional else "EDM2-S unconditional · ImageNet-512 · autoguidance 2.85", nfe=m["nfe"], method=m["method"],
                            cfg="autoguidance 1.4" if conditional else "autoguidance 2.85", seeds=len(runs), cost="MMD" if kind == "ours" else "",
                            control_space=("S2 full-history" + (", analytic first step" if "AFS" in m["method"] else ", fixed analytic first step, first sum free" if "final" in m["method"] else "")) if kind == "ours" else "", endpoint="free" if kind == "ours" else "",
                            value=f"{m[c]:.4g}" if k == "heldout" else round(m[c], DIGITS[k]), sd="" if c + "_sd" not in m else f"{m[c + '_sd']:.2g}" if k == "heldout" else round(m[c + "_sd"], DIGITS[k]),
                            metric=metric, protocol="1,000 test noises against the first 2,000 rows of the teacher bank" if k == "heldout" else f"{count // 1000}k samples per run; NFE = guided evaluations (main + guider)",
                            control_files="; ".join(f"results/experiments/uncond_autog/controls/{r['source'].removesuffix('_50k.json')}.json" for r in runs) if kind in ("ours", "learned_baseline") else "",
                            results_files="; ".join("results/experiments/uncond_autog/" + (r["source"] if "/" in r["source"] else "scores/" + r["source"]) for r in runs),
                            code_commit=runs[0]["code_commit"], internal_names="edm2" if conditional else "edm2_uncond_autog", status="diagnostic-only" if kind in ("check", "teacher") else "canonical", notes=note))
    if new:
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fields, restval="", lineterminator="\r\n" if b"\r\n" in path.read_bytes()[:2000] else "\n").writerows(new)
        print(f"registered {new[0]['row_id']}-{new[-1]['row_id']}")


if __name__ == "__main__":
    rows = published()
    assert len(rows) == 3
    m = mean(rows)
    (E / "tracker").mkdir(exist_ok=True)
    free, trained, check = solvers(), ours(), [*learned(), *teachers(), *checks()]
    table = [*rows, m, *free, *(r for mean_row, runs in trained for r in (*runs, mean_row)), *check]
    fields = list(dict.fromkeys(k for r in table for k in r))
    with open(E / "tracker/uncond_autog.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    if "--register" in sys.argv:
        register([(m, rows), *((r, [r]) for r in free), *trained, *((r, [r]) for r in check)])
