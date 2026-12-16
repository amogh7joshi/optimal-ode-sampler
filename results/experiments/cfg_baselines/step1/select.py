"""Phase 2: pick, per (model, method, nfe), the scale with the lowest FID-10k (mean over seeds; one seed exists for every cell),
write curves.csv + selected_scales.json, and (--submit) one FID-50k + FD-DINOv2 job per cell at the selected scale.
After the 50k jobs: python select.py --collect  -> selected.csv (FID-50k mean +- SE over seeds, FD-DINOv2, n seeds).
Run from the repo root with PYTHONPATH=results/experiments/cfg_baselines/step1 (or from this folder's parent).
"""
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict

from cells import GRID, HERE, ROOT, cells

sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"


def curves() -> list[dict]:
    rows = []
    for c in cells():
        for g in GRID:
            p = HERE / "scores" / f"{c['name']}_10k_g{g}.json"
            if p.exists():
                rows.append(dict(model=c["model"], method=c["method"], nfe=c["nfe"], seed=c["seed"], guidance=g, fid10k=json.loads(p.read_text())["fid"], fd=""))
    return rows


def select(rows: list[dict]) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["model"], r["method"], r["nfe"])][r["guidance"]].append(r["fid10k"])
    sel = {}
    for key, by_g in groups.items():
        assert set(by_g) == set(GRID), f"incomplete curve {key}: {sorted(by_g)}"
        mean = {g: statistics.mean(v) for g, v in by_g.items()}
        sel[key] = dict(guidance=min(mean, key=mean.get), curve=mean)
    return sel


def main() -> None:
    rows = curves()
    with open(HERE / "curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["model", "method", "nfe", "seed", "guidance", "fid10k", "fd"])
        w.writeheader()
        w.writerows(rows)
    if "--collect" in sys.argv:
        return collect()
    sel = select(rows)
    out = {f"{m}|{me}|{n}": v for (m, me, n), v in sorted(sel.items())}
    (HERE / "selected_scales.json").write_text(json.dumps(stamp(dict(rule="lowest seed-mean FID-10k on val noise", cells=out)), indent=1))
    print(len(sel), "cells selected")
    if "--submit" in sys.argv:
        jobs = {}
        for c in cells():
            g = sel[(c["model"], c["method"], c["nfe"])]["guidance"]
            n, f = c["nfe"], 1.0 if c["model"] == "sit" else 1.7
            minutes = math.ceil((336 + 136 * n) * f * 1.5 / 60) + 5
            o = HERE / "scores" / f"{c['name']}_50k.json"
            log = HERE / "logs" / f"p2_{c['name']}.log"
            script = f"set -e; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=third_party/pot:$PYTHONPATH; [ -s {o} ] || {PY} scripts/evaluate.py --model {c['model']} {c['args']} --guidance {g} --out {o}"
            cmd = ["sbatch", "--parsable", "-A", "fheide", "--gres=gpu:1", "--cpus-per-task=8", "--mem=20G", "-t", str(minutes), "-J", f"s1b_{c['name']}"[:60],
                   f"--output={log}", f"--error={log}", f"--chdir={ROOT}", "--wrap", script]
            jobs[c["name"]] = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        (HERE / "jobs_phase2.json").write_text(json.dumps(jobs, indent=1))
        print(",".join(jobs.values()))


def collect() -> None:
    sel = json.loads((HERE / "selected_scales.json").read_text())["cells"]
    groups = defaultdict(list)
    for c in cells():
        p = HERE / "scores" / f"{c['name']}_50k.json"
        if p.exists():
            groups[(c["model"], c["method"], c["nfe"])].append(json.loads(p.read_text()))
    with open(HERE / "selected.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "method", "nfe", "selected_guidance", "fid50k_mean", "fid50k_se", "fd_dinov2", "n_seeds", "fid10k_curve"])
        for (m, me, n), rs in sorted(groups.items()):
            fids = [r["fid"] for r in rs]
            se = statistics.stdev(fids) / math.sqrt(len(fids)) if len(fids) > 1 else ""
            fd = [r.get("fd_dinov2", r.get("fd")) for r in rs]
            fd = statistics.mean(fd) if all(x is not None for x in fd) else ""
            s = sel[f"{m}|{me}|{n}"]
            w.writerow([m, me, n, s["guidance"], round(statistics.mean(fids), 3), se if se == "" else round(se, 3), fd if fd == "" else round(fd, 2), len(rs),
                        ";".join(f"{g}:{v:.2f}" for g, v in s["curve"].items())])


if __name__ == "__main__":
    main()
