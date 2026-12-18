"""metrics_v2 readout: IS, CLIP score and CLIP accuracy next to FID for Tables 1-3 at NFE 4, the reference solvers and real images.

python results/experiments/metrics_v2/collect.py     -> metrics_v2.csv (tracker dataset) and table.md in the main checkout
Check: FID of every rescored cell against the value the table already reports (docs/tracker/main_benchmark.csv).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from provenance import stamp

ROOT = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
OUT = ROOT / "results/experiments/metrics_v2"
TABLES = {1: ("edm2", "EDM2-S · ImageNet-512 · autoguidance 1.4"), 2: ("sit", "SiT-XL/2 · ImageNet-256 · CFG 1.375"), 3: ("flowdcn", "FlowDCN-XL · ImageNet-256 · CFG 1.375")}
NAMES = dict(euler="Euler", dpmpp3m="DPM-Solver++(3M)", unipc3="UniPC-3", ipndm="iPNDM", ab3="AB3", gits="GITS", ld3="LD3", amed="AMED", gs="GS", gas="GAS",
             dss="DSS (official recipe · retrained)", ours="Ours")
TRACKER = dict(gs="gs_full", gas="gas_full", ld3="ld3_full", amed="amed_full", dss="dss_retrained")
METRICS = ("fid", "inception_score", "clip_score", "clip_top1", "clip_top5")
KEYS = ("euler", "dpmpp3m", "unipc3", "ipndm", "ab3", "gits", "ld3", "amed", "gs", "gas", "dss", "ours")


def read(name: str) -> dict | None:
    path = OUT / "scores" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def row(table: int, model: str, label: str, kind: str, nfe, runs: list[dict], reported: str = "") -> dict:
    out = dict(key="", table=table, model=model, method=label, kind=kind, nfe=nfe, seeds=len(runs))
    for m in METRICS:
        values = np.array([r[m] for r in runs]) * (100 if m.startswith("clip_top") else 1)
        out[m], out[f"{m}_sd"] = round(float(values.mean()), 3), round(float(values.std(ddof=1)), 3) if len(runs) > 1 else ""
    out["inception_score_split_sd"] = round(float(np.mean([r["inception_score_sd"] for r in runs])), 2)
    out["fid_in_table"] = reported
    return out


def main() -> None:
    with open(ROOT / "docs/tracker/main_benchmark.csv") as f:
        reported = {(r["model_key"], r["method_key"]): r["value"] for r in csv.DictReader(f) if r["nfe"] == "4" and r["metric"] == "fid50k"}
    rows, missing = [], []
    for table, (key, model) in TABLES.items():
        real = read("imagenet512_validation" if key == "edm2" else "imagenet256_validation")
        if real:
            rows.append(dict(row(table, model, "Real validation images", "ceiling", "", [real]), key=f"{key}_real"))
        if reference := read(f"{key}_reference"):
            rows.append(dict(row(table, model, "Reference solver (Heun-64)" if key == "edm2" else "Reference solver (Euler-250)", "reference", reference.get("nfe", 250), [reference]), key=f"{key}_reference"))
        for method in KEYS:
            names = [f"{key}_ours_seed{s}" for s in (123, 124, 125)] if method == "ours" else [f"{key}_{method}"]
            runs = [r for r in map(read, names) if r]
            if runs:
                rows.append(row(table, model, NAMES[method], "ours" if method == "ours" else "baseline", 4, runs, reported.get((key, TRACKER.get(method, method)), "")))
                rows[-1]["key"] = f"{key}_{method}"
            if len(runs) < len(names) and (key, TRACKER.get(method, method)) in reported:
                missing.append(f"{key} {method}")
    with open(OUT / "metrics_v2.csv", "w", newline="") as f:
        out = csv.DictWriter(f, [*rows[0], "code_commit"])
        out.writeheader()
        out.writerows(dict(r, code_commit=stamp({})["code_commit"]) for r in rows)
    pm = lambda r, m, d: f"{r[m]:.{d}f}" + (f" ± {r[m + '_sd']:.{d}f}" if r[m + "_sd"] != "" else "")  # noqa: E731
    lines = []
    for table, (key, model) in TABLES.items():
        sub = [r for r in rows if r["table"] == table]
        lines += [f"\n### Table {table}: {model}\n", "| method | seeds | FID | FID in table | IS | CLIP score | CLIP top-1 % | CLIP top-5 % |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['method']} | {r['seeds']} | {pm(r, 'fid', 2)} | {r['fid_in_table']} | {pm(r, 'inception_score', 1)} | {pm(r, 'clip_score', 2)} | {pm(r, 'clip_top1', 1)} | {pm(r, 'clip_top5', 1)} |" for r in sub]
        cells = [r for r in sub if r["kind"] in ("baseline", "ours")]
        ranks = {m: np.argsort(np.argsort([r[m] * (1 if m == "fid" else -1) for r in cells])) for m in METRICS}
        lines.append("\nSpearman with FID over the methods: " + ", ".join(f"{m} {np.corrcoef(ranks['fid'], ranks[m])[0, 1]:.2f}" for m in METRICS[1:]))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\nmissing:", missing)


if __name__ == "__main__":
    main()
