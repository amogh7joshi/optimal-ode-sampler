"""Builds part3_consistency.md body tables from part3_entries.json + part3_pairs.csv (run after report.py)."""
import csv, json, os, sys
from pathlib import Path
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/integrity_d0")
ent = json.load(open(OUT / "part3_entries.json"))["entries"]
pairs = list(csv.DictReader(open(OUT / "part3_pairs.csv")))
PK = {"sit50": "50k, noise seed20 (=make_pairs(20,50k)), ADM ref", "sit10": "10k, val noise 9000000, ADM ref", "edm50": "50k, seeds 0-49999, EDM2 ref (not ADM)", "edm10": "10k, val seeds 9000000+, EDM2 ref",
      "pix50": "50k, seeds 0-49999, EDM ref (not ADM)"}
import re
def comp(files):
    fs = [re.sub(r"\[.*\]$", "", f) for f in files]
    fs = [re.sub(r"_sd[23]_", "_", re.sub(r"_r[23]_", "_", f)) if "scores_adm" in f or "results.jsonl" in f else f for f in fs]
    if len(set(fs)) == 1: return fs[0]
    t = [re.sub(r"s(123|124|125)", "s#", f) for f in fs]
    if len(set(t)) == 1 and len(fs) > 1: return t[0].replace("s#", "s{123,124,125}")
    if len(fs) == 1: return fs[0]
    d = os.path.dirname(fs[0]); b = [os.path.basename(f) for f in fs]
    return f"{d}/{{{', '.join(b)}}}" if all(os.path.dirname(f) == d for f in fs) else "; ".join(fs)
def keep(e):
    t = e["tracker"]
    if e.get("reused"): return "A1 mmd" in e["arm"]
    if t == "main_benchmark.csv" or t.startswith("final_ours sel") or t == "endpoint_summary.csv": return "[" not in e["row"]
    if t == "cfg_summary.csv": return e.get("objective", "mmd") == "mmd" and e["cfg"].split(" ")[0] == "1.375" and e.get("train_cfg", "1.375") == "1.375"
    if t == "pixel_gap/tracker_summary.csv": return e["arm"].startswith("pixel_gap base")
    return False
multi = {}
for e in ent:
    if keep(e): multi.setdefault((e["model"], e["nfe"]), []).append(e)
order = ["sit", "flowdcn", "edm2", "cifar10", "ffhq", "afhqv2"]
L = []
for m in order:
    for (mm, n), es in sorted(multi.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if mm != m: continue
        places = {e["tracker"] for e in es}
        if len(es) < 2: continue
        L.append(f"\n#### {m} N={n}\n")
        L.append("| # | tracker dataset :: row | FID mean ± sd (n seeds) | per-seed | code version | CFG | endpoint (sigma_N mean, min-max) | FID protocol | training | control / score files |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for i, e in enumerate(sorted(es, key=lambda x: (x["n_eval"] != 50000, x["tracker"], x["row"])), 1):
            sg = "" if e["sigma_N_mean"] is None else f" ({e['sigma_N_mean']:.3g}, {e['sigma_N_min']:.3g}-{e['sigma_N_max']:.3g})"
            sd = "n/a (single seed)" if e["sd"] is None else f"{e['sd']:.3f}"
            L.append(f"| {i} | {e['tracker']} :: {e['row']}{' [reuse of another row]' if e.get('reused') else ''} | {e['mean']:.3f} ± {sd} ({e['n_seeds']}) | {' / '.join(f'{s['fid']:.2f}' for s in e['seeds'])} | {e['code']} | {e['cfg']} | {e['endpoint']}{sg} | {PK[e['protocol_key']]} | {e['cost']}; {e['budget']}; steps {e['steps'] or '-'} | C: {comp([s['control'] for s in e['seeds']])}; S: {comp([s['score'] for s in e['seeds']])} |")
open(OUT / "part3_tables.md", "w").write("\n".join(L) + "\n")
print(len(L))
