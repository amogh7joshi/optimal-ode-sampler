"""Builds manifest.json: per model the classical arms with FID-50k at N in {3,4,5,6,8,10} read from the existing score files."""
import json
import re

R = '.'
O = f'{R}/consolidated/rank_agreement'
NS = {3, 4, 5, 6, 8, 10}
EDM_METHODS = {'euler', 'ipndm', 'ipndm_afs', 'dpmpp2m', 'dpmpp3m', 'dpmpp3m_afs', 'unipc3', 'deis3', 'heun_ds', 'dpm2'}
EDM2_ARMS = {'euler_poly7', 'heun_edm_poly7', 'heun_ds_poly7', 'ipndm_poly7', 'dpmpp2m_logsnr', 'dpmpp2m_poly7', 'dpmpp3m_logsnr', 'dpmpp3m_poly7', 'unipc3_logsnr', 'unipc3_poly7', 'gits_ipndm'}


def from_json(path, suffix, only=None):
    out = []
    for k, v in json.load(open(path)).items():
        m = re.fullmatch(r'(.+)_N(\d+)_' + re.escape(suffix), k)
        if not m or m.group(1).startswith('ctl_') or int(m.group(2)) not in NS:
            continue
        if only and m.group(1) not in only:
            continue
        out.append(dict(arm=f'{m.group(1)}_N{m.group(2)}', method=m.group(1), n=int(m.group(2)), fid50k=v['fid']))
    return out


def from_edm(path, dataset):
    seen, out = {}, []
    for line in open(path):
        r = json.loads(line)
        if r['method'] not in EDM_METHODS or r['nfe'] not in NS or r.get('dataset') != dataset or r.get('n') != 50000:
            continue
        seen.setdefault((r['method'], r['nfe']), r)
    for (m, n), r in sorted(seen.items()):
        base = m[:-4] if m.endswith('_afs') else m
        arm = f'{base}:{n}' + (':afs' if m.endswith('_afs') else '')
        out.append(dict(arm=arm, method=m, n=n, fid50k=r['fid']))
    return out


def from_edm2(path):
    seen = {}
    for line in open(path):
        r = json.loads(line)
        if r.get('method') in EDM2_ARMS and r['nfe'] in NS and r.get('preset', 'edm2-img512-s-guid-fid') == 'edm2-img512-s-guid-fid' and not r.get('pop'):
            seen.setdefault((r['method'], r['nfe']), r)
    return [dict(arm=f'{m}', method=m, n=n, fid50k=r['fid']) for (m, n), r in sorted(seen.items())]


man = dict(
    sit=from_json(f'{R}/sit_xl2/adm_eval/scores_adm_all.json', 'cfg1.375ch4'),
    flowdcn=from_json(f'{R}/flowdcn/scores_adm.json', 'cfg1.375ch4'),
    dit=from_json(f'{R}/dit_xl2/scores_adm.json', 'cfg1.5', only={'euler', 'heun', 'ipndm'}),
    edm2=from_edm2(f'{R}/edm2_img512/results.jsonl'),
    cifar=from_edm(f'{R}/edm_cifar/results.jsonl', None),
    ffhq=from_edm(f'{R}/edm_ffhq_afhq/results.jsonl', 'ffhq'),
    afhq=from_edm(f'{R}/edm_ffhq_afhq/results.jsonl', 'afhqv2'),
)
json.dump(man, open(f'{O}/manifest.json', 'w'), indent=1)
print({k: len(v) for k, v in man.items()})
