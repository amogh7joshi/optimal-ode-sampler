"""E9 guidance transfer (no training): FINAL B EMA controls designed at one guidance setting, run unchanged at other guidance settings, scored against the baselines already evaluated there.
SiT-XL/2 (designed at g1375c4) -> nocfg and g15c3 (FID-50k ADM, make_pairs(20, 50000, balanced)); EDM2-S (designed at guid-fid) -> edm2-img512-s-fid, unguided, EMA 0.130 net (FID-50k + FD-DINOv2-50k, seeds 0-49999).
CLI: gen_sit --guid G --n N --seed S --shards 0,1 | score | submit."""
import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

R = '.'
sys.path.insert(0, f'{R}/sit_xl2/final_ours/scripts')
import final_flow as ff  # noqa: E402

OC = Path(ff.ROOT) / R
E9 = OC / 'final_ours' / 'analysis' / 'E9_guidance'
SELF = f'{R}/final_ours/analysis/E9_guidance/scripts/e9_guidance.py'
STRUCT = f'{R}/edm2_img512/structure/scripts/structure.py'
NS, SEEDS = (4, 6), ff.SEEDS
SIT_GUIDS = dict(nocfg='1ch4', g15c3='1.5')
SIT_SRC = OC / 'final_ours' / 'sit' / 'controls'
EDM_SRC = OC / 'final_ours' / 'edm2' / 'controls'
EDM_CTL = E9 / 'edm2' / 'controls'
EDM_RES = E9 / 'edm2' / 'results.jsonl'
EDM_SUFFIX = '_xfer_noguid50k'
EDM_PRESET = 'edm2-img512-s-fid'


def sit_dir(guid):
    d = E9 / 'sit' / guid
    for sub in ('controls', 'feats_adm', 'logs'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def gen_sit(guid, n, seed, shards):
    d = sit_dir(guid)
    ctl = f'B_N{n}_s{seed}_ema'
    shutil.copy(SIT_SRC / f'{ctl}.json', d / 'controls' / f'{ctl}.json')
    ff.sc.GUIDANCE = guid
    ff.OUT['sit'] = d
    ff.gen('sit', ctl, 'eval', shards)


def sit_baselines(suffix, n):
    allr = json.load(open(OC / 'sit_xl2' / 'adm_eval' / 'scores_adm_all.json'))
    out = {}
    for k, v in allr.items():
        m = re.fullmatch(rf'([a-z0-9_]+)_N{n}_cfg{re.escape(suffix)}', k)
        if m and not k.startswith('ctl_') and isinstance(v, dict) and v.get('fid') is not None:
            out[m.group(1)] = v['fid']
    return out


def edm_baselines(n):
    out = {}
    for line in open(OC / 'edm2_img512' / 'results.jsonl'):
        r = json.loads(line)
        if r.get('preset') == EDM_PRESET and r.get('source', '').startswith('official') and r.get('nfe') == n and r.get('fid') is not None:
            out[r['method'].replace('_noguid', '')] = (r['fid'], r.get('fd_dinov2'))
    return out


def score():
    lines = ['# E9 guidance transfer: FINAL B EMA controls run unchanged at a guidance setting they were not designed for', '']
    own = json.load(open(OC / 'final_ours' / 'sit' / 'results_50k.json'))
    for guid, suffix in SIT_GUIDS.items():
        d = sit_dir(guid)
        ff.OUT['sit'] = d
        ff.score('sit', 'B')
        res = json.load(open(d / 'results_50k.json')) if (d / 'results_50k.json').exists() else {}
        lines += [f'## SiT-XL/2, controls designed at g1375c4 (cfg 1.375, 4 ch), run at {guid} (baseline key suffix _cfg{suffix}); FID-50k ADM', '',
                  '| N | transfer FID s123 / s124 / s125 | mean | B at its design guidance (mean) | best baseline at target guidance | all baselines at target guidance |', '|---|---|---|---|---|---|']
        for n in NS:
            t = [res.get(f'B_N{n}_s{s}_ema', {}).get('fid') for s in SEEDS]
            o = [own.get(f'B_N{n}_s{s}_ema', {}).get('fid') for s in SEEDS]
            b = sit_baselines(suffix, n)
            bb = min(b.items(), key=lambda kv: kv[1]) if b else ('-', float('nan'))
            tv = [x for x in t if x is not None]
            lines.append(f"| {n} | {' / '.join('pending' if x is None else f'{x:.3f}' for x in t)} | {sum(tv) / len(tv):.3f} |" if tv else f"| {n} | pending | - |")
            lines[-1] += f" {sum(x for x in o if x) / max(1, len([x for x in o if x])):.3f} | {bb[0]} {bb[1]:.3f} | {', '.join(f'{k} {v:.2f}' for k, v in sorted(b.items(), key=lambda kv: kv[1]))} |"
        lines.append('')
    rows = {}
    if EDM_RES.exists():
        for line in open(EDM_RES):
            r = json.loads(line)
            rows[r['method']] = r
    lines += [f'## EDM2-S, controls designed at guid-fid (net 0.025 + XS guider, w 1.40), run at {EDM_PRESET} (net 0.130, no guidance); FID-50k / FD-DINOv2-50k, seeds 0-49999', '',
              '| N | transfer FID s123 / s124 / s125 | transfer FD-DINOv2 s123 / s124 / s125 | baselines at target (FID / FD-DINOv2) |', '|---|---|---|---|']
    for n in NS:
        rr = [next((r for r in rows.values() if r['control'].endswith(f'finB_N{n}_s{s}_ema.json')), None) for s in SEEDS]
        b = edm_baselines(n)
        f = lambda key: ' / '.join('pending' if r is None else f'{r[key]:.3f}' for r in rr)
        lines.append(f"| {n} | {f('fid')} | {f('fd_dinov2')} | {', '.join(f'{k} {v[0]:.2f} / {v[1]:.1f}' for k, v in sorted(b.items(), key=lambda kv: kv[1][0]))} |")
    lines += ['', 'Code: final_ours/analysis/E9_guidance/scripts/e9_guidance.py. SiT gens reuse final_flow.gen with sit_common.GUIDANCE overridden; EDM2 gens reuse structure.py shard with EDM2_PRESET set.']
    (E9 / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def edm_wall(n):
    t = json.load(open(OC / 'edm2_img512' / 'logs' / 'ours_sanity.json'))
    per1k = n * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5
    return math.ceil(1.3 * 25 * per1k / 60 + 6)


def submit():
    jobs, ids = {}, []
    for guid in SIT_GUIDS:
        d = sit_dir(guid)
        ff.OUT['sit'] = d
        for n in NS:
            for s in SEEDS:
                for sh in ('0,1', '2,3', '4'):
                    name = f'e9_{guid}_N{n}_s{s}_{sh.replace(",", "")}'
                    jid = ff.sbatch('sit', name, ff.gen_wall('sit', n, len(sh.split(','))), f'gen_sit --guid {guid} --n {n} --seed {s} --shards {sh}', 0, script=SELF)
                    ids.append(jid)
                    jobs[name] = jid
    EDM_CTL.mkdir(parents=True, exist_ok=True)
    (E9 / 'edm2' / 'logs').mkdir(parents=True, exist_ok=True)
    for n in NS:
        for s in SEEDS:
            ctl = f'finB_N{n}_s{s}_ema'
            shutil.copy(EDM_SRC / f'{ctl}.json', EDM_CTL / f'{ctl}.json')
            for i in range(2):
                name = f'e9_edm2_noguid_N{n}_s{s}_{i}'
                log = E9 / 'edm2' / 'logs' / f'{name}.log'
                cmd = (f'cd {ff.ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EDM2_PRESET={EDM_PRESET} && {ff.PY} {STRUCT} shard --name {ctl} --shard {i} --nshards 2 '
                       f'--num-images 50000 --seed-start 0 --suffix {EDM_SUFFIX} --ctl-dir {EDM_CTL} --results {EDM_RES}')
                args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={edm_wall(n)}', '--nice=0', '--gres=gpu:1',
                        f'--job-name={name}', f'--output={log}', f'--error={log}', '--wrap', cmd]
                jid = ff.subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
                ids.append(jid)
                jobs[name] = jid
    ff.OUT['sit'] = E9 / 'sit'
    (E9 / 'sit' / 'logs').mkdir(parents=True, exist_ok=True)
    jobs['score'] = ff.sbatch('sit', 'e9_score', 65, 'score', 0, 'afterany:' + ':'.join(ids), gpu=False, script=SELF)
    json.dump(jobs, open(E9 / 'jobs.json', 'w'), indent=1)
    print(len(ids), 'gen jobs; score', jobs['score'], flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['gen_sit', 'score', 'submit'])
    pa.add_argument('--guid', choices=list(SIT_GUIDS))
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int)
    pa.add_argument('--shards', default='0')
    a = pa.parse_args()
    if a.cmd == 'gen_sit':
        gen_sit(a.guid, a.n, a.seed, [int(x) for x in a.shards.split(',')])
    elif a.cmd == 'score':
        score()
    else:
        submit()


if __name__ == '__main__':
    main()
