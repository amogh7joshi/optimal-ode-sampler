"""search/README.md: selection table (FID-10k / FD-DINOv2-10k on validation seeds 9000000-9009999) for every scored config, final and ema rules, seeds 123/124."""
import json
import re
from pathlib import Path

SEARCH = Path(__file__).resolve().parents[1]
X = SEARCH.parent
CONFIGS = [('mmdlast', 'headline (cubic MMD, DINOv2-B CLS)'), ('v3xi', 'V3 free query noise xi'), ('v4a', 'V4a CLS + mean patch, cubic'), ('v5fd', 'V5 Frechet distance'),
           ('v6rbf', 'V6 RBF 0.5/1/2 x median'), ('v7cls', 'V7 class-weighted cubic'), ('v8dinommd', 'V8 paired DINO + MMD'), ('freeend', 'free endpoint sigma_N'),
           ('c3rbfbank', 'C3 V6 RBF, generated-side kernel mean from a 20-batch FIFO bank'), ('c5cfg', 'C5 per-step CFG weight as a control (cubic MMD)')]
PAT = re.compile(r'^ours_(?P<cfg>.+)_N(?P<n>\d+)_s(?P<seed>\d+)_(?P<rule>final|ema)_val10k$')


def main():
    rows = {}
    for line in open(X / 'results.jsonl'):
        r = json.loads(line)
        m = PAT.match(r.get('method', ''))
        if m and str(r.get('seeds', '')).startswith('9000000'):
            rows[(m['cfg'], int(m['n']), m['rule'], int(m['seed']))] = r
    fmt = lambda r, k: f"{r[k]:.3f}" if r else 'missing'  # noqa: E731
    lines = ['# EDM2 Stage-1 selection scores (section T, reduced scope)', '',
             'FID-10k and FD-DINOv2-10k on validation noise seeds 9000000-9009999 (disjoint from the 50k eval seeds 0-49999; selection only, never the eval seeds). '
             'oc_edm2.py shard --num-images 10000 --seed-start 9000000 --suffix _val10k; rows in edm2_img512/results.jsonl (method ours_<name>_<rule>_val10k). Rule final = last iterate, ema = EMA 0.95 of the iterates.', '',
             '| config | N | rule | s123: FID-10k | s124: FID-10k | s123: FD-DINOv2-10k | s124: FD-DINOv2-10k | mean FID | mean FD |', '|---|---|---|---|---|---|---|---|---|']
    for cfg, desc in CONFIGS:
        for n in (4, 6):
            for rule in ('final', 'ema'):
                a, b = rows.get((cfg, n, rule, 123)), rows.get((cfg, n, rule, 124))
                mf = f"{(a['fid'] + b['fid']) / 2:.3f}" if a and b else '-'
                md = f"{(a['fd_dinov2'] + b['fd_dinov2']) / 2:.3f}" if a and b else '-'
                lines.append(f'| {cfg} ({desc}) | {n} | {rule} | {fmt(a, "fid")} | {fmt(b, "fid")} | {fmt(a, "fd_dinov2")} | {fmt(b, "fd_dinov2")} | {mf} | {md} |')
    snr = []
    for n in (4, 6):
        for sd in (123, 124):
            p = X / 'controls' / f'c3rbfbank_N{n}_s{sd}.json'
            if p.exists():
                c = json.load(open(p))
                snr.append(f'| c3rbfbank_N{n}_s{sd} | {c["grad_snr"]:.4g} | {c["grad_snr_unbiased"]:.4g} | {c["gen_bank_size"]} |')
            c5 = X / 'controls' / f'c5cfg_N{n}_s{sd}_final.json'
            if c5.exists():
                snr.append(f'| c5cfg_N{n}_s{sd} final w_k | {", ".join(f"{x:.3f}" for x in json.load(open(c5))["cfg_w"])} | | |')
    if snr:
        lines += ['', 'C3 control-gradient SNR at the end of training (16 minibatches of 32 calib noises; bank estimator vs unbiased V6 cost at the same controls); C5 learned per-step CFG weights (init 1.40).', '',
                  '| control | SNR bank / w_k | SNR unbiased | bank vectors |', '|---|---|---|---|'] + snr
    (SEARCH / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
