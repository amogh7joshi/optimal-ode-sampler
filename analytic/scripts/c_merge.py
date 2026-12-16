"""Analytic Phase C merge: Adam baseline curves from its logs (not rerun) vs gn_c.py runs; time/NFE to reach Adam's best val MSE, final test MSE; results_c.json + figs."""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Z = Path('analytic')
S = Path('results/experiments/sit_xl2')
E = Path('results/experiments/edm_cifar')
NS = (3, 4, 5, 10)
METHODS = ('lm', 'vpadam', 'vplm', 'vpadam32')
COLORS = dict(adam='#444444', lm='#1f77b4', vpadam='#2ca02c', vplm='#d62728', vpadam32='#9467bd')
LINE = re.compile(r"it=(\d+) loss=\S+ val=\S+ \{'mse': ([0-9.eE+-]+)\} (\d+)s")


def adam_curve(model, n):
    """(it, seconds, NFE, val MSE) from the Adam log; NFE = 4 * 32 * N per iteration (fwd + checkpointed reverse) + val_n * N per val evaluation (every 10 its)."""
    if model == 'sit':
        log, ctl, val_n = S / f'controlled/logs/d_g1375c4_s_mse_N{n}.log', json.load(open(S / f'controlled/controls/g1375c4_s_mse_N{n}.json')), 128
        init = ctl['norm']['mse']
    else:
        log, ctl, val_n = E / f'logs/scratch_s_mse_N{n}.log', json.load(open(E / f'controls/s_mse_N{n}.json')), 256
        init = ctl['val_init_raw']['mse']
    pts = [(0, 0.0, 0, init)]
    for m in LINE.finditer(open(log).read()):
        it = int(m.group(1))
        pts.append((it, float(m.group(3)), it * 4 * 32 * n + (it // 10) * val_n * n, float(m.group(2))))
    return pts, ctl


def first_reach(curve, target):
    for t, nfe, v in curve:
        if v <= target * (1 + 1e-9):
            return dict(t=t, nfe=nfe)
    return None


def main():
    runs = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(Z / 'c_runs/*.json')) if '_check' not in f}
    out = dict(notes='Adam baseline not rerun (curves parsed from its logs). target = Adam best val MSE (its selection criterion). '
                     'NFE = forward-equivalent evals per sample-step: fwd 1, jvp tangent 1/direction, jvp primal 1/primal, checkpointed reverse 3; val evals included.',
               table={}, init_sensitivity={})
    fig_t, ax_t = plt.subplots(2, 4, figsize=(20, 9))
    fig_n, ax_n = plt.subplots(2, 4, figsize=(20, 9))
    for r_i, model in enumerate(('sit', 'edm')):
        for c_i, n in enumerate(NS):
            try:
                pts, ctl = adam_curve(model, n)
            except FileNotFoundError:
                continue
            target = min(p[3] for p in pts)
            t_best = next(p for p in pts if p[3] == target)
            row = dict(adam=dict(best_val=target, t_best=t_best[1], nfe_best=t_best[2], iters=ctl['iters'], test_mse_json=ctl['test_mse']))
            for ax, xi in ((ax_t[r_i, c_i], 1), (ax_n[r_i, c_i], 2)):
                ax.plot([p[xi] for p in pts], [p[3] for p in pts], color=COLORS['adam'], label='Adam (baseline)')
            for meth in METHODS:
                rr = runs.get(f'{model}_{meth}_N{n}')
                if rr is None:
                    row[meth] = dict(missing=True)
                    continue
                curve = [(l['t'], l['nfe'], l['val']) for l in rr['log']]
                run_best = [(c[0], c[1], min(x[2] for x in curve[:k + 1])) for k, c in enumerate(curve)]
                row[meth] = dict(reach=first_reach(curve, target), best_val=rr['best']['val'], best_t=rr['best']['t'], iters=rr['iters'], test_mse=rr['test_mse'],
                                 calib_mse=rr['calib_mse'], adam_test_mse=rr['adam']['test_mse'], adam_calib_mse=rr['adam']['calib_mse'], vmap_ok=rr['vmap_ok'],
                                 hard_stopped=rr['hard_stopped'], accept_rate=(sum(1 for l in rr['log'][1:] if l.get('acc')) / max(1, len(rr['log']) - 1)) if meth in ('lm', 'vplm') else None,
                                 timing=rr['timing'], nfe_total=rr['nfe_total'], control=rr['control'])
                for ax, xi in ((ax_t[r_i, c_i], 0), (ax_n[r_i, c_i], 1)):
                    ax.plot([c[xi] for c in run_best], [c[2] for c in run_best], color=COLORS[meth], label=meth)
            for ax, lab in ((ax_t[r_i, c_i], 'wall-clock s'), (ax_n[r_i, c_i], 'NFE (fwd-equivalent)')):
                ax.axhline(target, color='k', ls=':', lw=0.8)
                ax.set_yscale('log')
                ax.set_title(f'{model} N{n}')
                ax.set_xlabel(lab)
                ax.set_ylabel('val MSE (running best)')
                if lab.startswith('NFE'):
                    ax.set_xscale('log')
            out['table'][f'{model}_N{n}'] = row
        sens = {}
        for name, rr in runs.items():
            if name.startswith(f'{model}_') and '_N4' in name and name.split('_N4')[1] in ('', '_s2', '_p1', '_p2'):
                sens[name] = dict(init=rr['init'], seed=rr['args']['seed'], best_val=rr['best']['val'], test_mse=rr['test_mse'], iters=rr['iters'], control=rr['control'])
        out['init_sensitivity'][model] = sens
    ax_t[0, 0].legend()
    ax_n[0, 0].legend()
    for f, name in ((fig_t, 'gn_vs_adam_wallclock'), (fig_n, 'gn_vs_adam_nfe')):
        f.tight_layout()
        f.savefig(Z / f'figs/{name}.png', dpi=110)
    json.dump(out, open(Z / 'results_c.json', 'w'), indent=1)
    for k, row in out['table'].items():
        a = row['adam']
        print(f"{k} adam best val {a['best_val']:.5f} at {a['t_best']:.0f}s nfe {a['nfe_best']:.3g} test {a['test_mse_json']:.5f}")
        for meth in METHODS:
            m = row.get(meth, {})
            if m.get('missing') or not m:
                print(f'   {meth}: MISSING')
                continue
            rc = m['reach']
            print(f"   {meth}: reach {'never' if rc is None else f"{rc['t']:.0f}s nfe {rc['nfe']:.3g}"} best val {m['best_val']:.5f} test {m['test_mse']:.5f} "
                  f"(adam test {m['adam_test_mse']:.5f}) iters {m['iters']} acc {m['accept_rate']} vmap {m['vmap_ok']} hard_stop {m['hard_stopped']}")
    for model, sens in out['init_sensitivity'].items():
        for name, s in sorted(sens.items()):
            print(f"init {name}: {s['init']} seed {s['seed']} best val {s['best_val']:.5f} test {s['test_mse']:.5f}")


if __name__ == '__main__':
    main()
