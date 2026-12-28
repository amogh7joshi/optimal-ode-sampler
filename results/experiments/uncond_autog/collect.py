"""Directive J tracker dataset uncond_autog (CPU): one row per method x NFE x seed, then the mean and sample sd of each cell.

python results/experiments/uncond_autog/collect.py               # writes tracker/uncond_autog.csv in the main checkout
python results/experiments/uncond_autog/collect.py --register    # also appends the cells not yet in docs/REGISTRY.csv
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = M / "results/experiments/uncond_autog"
METRICS = dict(fid="fid50k", fd_dinov2="fd_dinov2", precision="precision", recall="recall", inception_score="inception_score")
DIGITS = dict(fid=3, fd_dinov2=2, precision=4, recall=4, inception_score=2)
METHOD = "Published sampler (Heun)"
NAMES = dict(fid="FID-50k", fd_dinov2="FD-DINOv2", precision="precision (Inception, k = 3)", recall="recall (Inception, k = 3)", inception_score="Inception Score (10 splits)")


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
    have = {(r["nfe"], r["method"]) for r in old if r["feeds"] == feeds}
    row_id, new = max(int(r["row_id"][1:]) for r in old), []
    for m, runs in cells:
        if (str(m["nfe"]), m["method"]) in have:
            continue
        for k, c in METRICS.items():
            note = "seeds = three noise sets (0-49999, 50000-99999, 100000-149999), no training" if m["kind"] == "ceiling" else "one run, noise seeds 0-49999, no training"
            row_id += 1
            new.append(dict(row_id=f"R{row_id:04d}", plain_name=f"{m['method']}, {m['nfe']} calls, unconditional autoguided EDM2-S [{NAMES[k]}]", claim="benchmark", feeds=feeds,
                            model="EDM2-S unconditional · ImageNet-512 · autoguidance 2.85", nfe=m["nfe"], method=m["method"], cfg="autoguidance 2.85", seeds=len(runs),
                            value=round(m[c], DIGITS[k]), sd=round(m[c + "_sd"], DIGITS[k]) if c + "_sd" in m else "", metric=NAMES[k],
                            protocol="50k samples per run; NFE = guided evaluations (main + guider)", results_files="; ".join(f"results/experiments/uncond_autog/scores/{r['source']}" for r in runs),
                            code_commit=runs[0]["code_commit"], internal_names="edm2_uncond_autog", status="canonical", notes=note))
    if new:
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fields, restval="", lineterminator="\r\n" if b"\r\n" in path.read_bytes()[:2000] else "\n").writerows(new)
        print(f"registered {new[0]['row_id']}-{new[-1]['row_id']}")


if __name__ == "__main__":
    rows = published()
    assert len(rows) == 3
    m = mean(rows)
    (E / "tracker").mkdir(exist_ok=True)
    fields = ["key", "method", "nfe", "seed", "kind", *METRICS.values(), *[c + "_sd" for c in METRICS.values()], "n_seeds", "source", "code_commit"]
    with open(E / "tracker/uncond_autog.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows([*rows, m, *(free := solvers())])
    if "--register" in sys.argv:
        register([(m, rows), *((r, [r]) for r in free)])
