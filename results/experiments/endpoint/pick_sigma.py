"""CPU job: choose the Exp B FID-10k-optimal endpoint of a model from expB/<model>_val10k/results.json (raw x at sigma).

Writes expB/<model>_opt.json and expB/<model>_sigmas50k.txt ("conventional,optimal", deduplicated) for the 50k reference run.
"""
import argparse
import json
from pathlib import Path

CONV = {"sit": 1e-5, "edm2": 0.002}
E = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
m = ap.parse_args().model
rows = json.loads((E / f"expB/{m}_val10k/results.json").read_text())["rows"]
raw = {r["sigma"]: r["fid"] for r in rows.values() if r["kind"] == "x at sigma"}
opt = min(raw, key=raw.get)
conv = min(raw, key=lambda s: abs(s - CONV[m]))
sig = sorted({conv, opt})
(E / f"expB/{m}_opt.json").write_text(json.dumps(dict(model=m, conventional=conv, optimal=opt, fid10k_raw=raw), indent=1))
(E / f"expB/{m}_sigmas50k.txt").write_text(",".join(f"{s:g}" for s in sig))
print(m, "conventional", conv, "optimal", opt, "->", sig)
