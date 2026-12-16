"""Appends one FID row (with dataset) to results.jsonl from an official compute_fid.py output file."""
import argparse
import json
import re

p = argparse.ArgumentParser()
p.add_argument("--dataset")
p.add_argument("--method")
p.add_argument("--nfe", type=int)
p.add_argument("--seeds")
p.add_argument("--schedule")
p.add_argument("--code")
p.add_argument("--notes", default="")
p.add_argument("--fidfile")
p.add_argument("--out")
a = p.parse_args()
raw = open(a.fidfile).read()
if "Traceback" in raw:
    raise SystemExit(f"refusing to record: error in {a.fidfile}")
hits = re.findall(r"FID EDM:\s*(\d+\.\d+)", raw)
if not hits:
    raise SystemExit(f"refusing to record: no FID line in {a.fidfile}")
rec = dict(dataset=a.dataset, method=a.method, nfe=a.nfe, fid=float(hits[-1]), n=50000, seeds=a.seeds, schedule=a.schedule, afs="false", source="ours", code=a.code, notes=a.notes)
open(a.out, "a").write(json.dumps(rec) + "\n")
print(rec)
