"""Directive J tracker dataset uncond_autog (CPU): one row per method x NFE x seed, then the mean and sample sd of each cell.

python results/experiments/uncond_autog/collect.py               # writes tracker/uncond_autog.csv in the main checkout
python results/experiments/uncond_autog/collect.py --register    # also appends the J0 means to docs/REGISTRY.csv (once)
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


def mean(rows: list[dict]) -> dict:
    r = rows[0]
    out = dict(key=f"{r['key'].rsplit('_', 1)[0]}_mean", method=r["method"], nfe=r["nfe"], seed="mean", kind=r["kind"], n_seeds=len(rows))
    for c in METRICS.values():
        out[c], out[c + "_sd"] = round(st.mean(x[c] for x in rows), 6), round(st.stdev(x[c] for x in rows), 6)
    return out


def register(m: dict, rows: list[dict]) -> None:
    path = M / "docs/REGISTRY.csv"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        old, fields = list(reader), reader.fieldnames
    assert not any("uncond_autog" in r["feeds"] for r in old), "already registered"
    start = max(int(r["row_id"][1:]) for r in old) + 1
    with open(path, "a", newline="") as f:
        out = csv.DictWriter(f, fields, restval="", lineterminator="\r\n" if b"\r\n" in path.read_bytes()[:2000] else "\n")
        for i, (k, c) in enumerate(METRICS.items()):
            note = "seeds = three noise sets (0-49999, 50000-99999, 100000-149999), no training"
            if k == "fid":
                note += "; published 3.86 is the best of three"
            if k == "fd_dinov2":
                note += "; the published 90.39 is of another preset (edm2-img512-s-uncond-autog-dino)"
            out.writerow(dict(row_id=f"R{start + i:04d}", plain_name=f"published 63-call Heun sampler, unconditional autoguided EDM2-S [{NAMES[k]}]", claim="benchmark",
                              feeds="tracker uncond_autog (section exp-uncond-autog)", model="EDM2-S unconditional · ImageNet-512 · autoguidance 2.85", nfe=63, method=METHOD,
                              cfg="autoguidance 2.85", seeds=len(rows), value=round(m[c], DIGITS[k]), sd=round(m[c + "_sd"], DIGITS[k]), metric=NAMES[k],
                              protocol="50k samples per set; NFE = guided evaluations (main + guider)", results_files="; ".join(f"results/experiments/uncond_autog/scores/{r['source']}" for r in rows),
                              code_commit=rows[0]["code_commit"], internal_names="edm2_uncond_autog", status="canonical", notes=note))
    print(f"registered R{start:04d}-R{start + len(METRICS) - 1:04d}")


if __name__ == "__main__":
    rows = published()
    assert len(rows) == 3
    m = mean(rows)
    (E / "tracker").mkdir(exist_ok=True)
    fields = ["key", "method", "nfe", "seed", "kind", *METRICS.values(), *[c + "_sd" for c in METRICS.values()], "n_seeds", "source", "code_commit"]
    with open(E / "tracker/uncond_autog.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows([*rows, m])
    if "--register" in sys.argv:
        register(m, rows)
