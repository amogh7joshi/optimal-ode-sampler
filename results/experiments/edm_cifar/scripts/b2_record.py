import argparse, json, re
p = argparse.ArgumentParser()
p.add_argument("--method"); p.add_argument("--nfe", type=int); p.add_argument("--n", type=int, default=50000)
p.add_argument("--seeds"); p.add_argument("--schedule"); p.add_argument("--afs"); p.add_argument("--source", default="official")
p.add_argument("--code"); p.add_argument("--notes", default=""); p.add_argument("--fidfile"); p.add_argument("--out")
a = p.parse_args()
raw = open(a.fidfile).read()
if 'Traceback' in raw or 'Error' in raw:
    raise SystemExit(f'refusing to record: error in {a.fidfile}')
hits = [l.strip() for l in raw.splitlines() if re.fullmatch(r"\s*\d+\.\d+\s*", l)] + re.findall(r"\bfid(?: edm)?\b\s*[:=]\s*(\d+\.\d+)", raw, re.I)
if not hits:
    raise SystemExit(f'refusing to record: no FID line in {a.fidfile}')
fid = float(hits[-1])
rec = dict(method=a.method, nfe=a.nfe, fid=fid, n=a.n, seeds=a.seeds, schedule=a.schedule, afs=a.afs, source=a.source, code=a.code, notes=a.notes)
open(a.out, "a").write(json.dumps(rec) + "\n")
print(rec)
