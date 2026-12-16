"""CPU analysis of the feedback diagnostic runs: Q1 gradient spread, Q2 cancellation/stationarity, Q3 predictability from inference-time observables (calib fit, test eval), Q4 open vs closed vs oracle."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPRegressor

FB = Path('analytic/feedback')
RUNS = FB / 'runs'
FIGS = FB / 'figs'
QS = (1, 10, 25, 50, 75, 90, 99)


def spread(g):
    m, s = g.mean(0), g.std(0)
    gn = np.linalg.norm(g, axis=1)
    return dict(mean=m.tolist(), std=s.tolist(), snr=(np.abs(m) / s).tolist(), tstat=(m / (s / np.sqrt(len(g)))).tolist(), quantiles={q: np.percentile(g, q, axis=0).tolist() for q in QS},
                corr=np.corrcoef(g.T).tolist(), norm_of_mean=float(np.linalg.norm(m)), mean_of_norm=float(gn.mean()), ratio=float(np.linalg.norm(m) / gn.mean()),
                var_fraction=float(1 - np.linalg.norm(m) ** 2 / (gn ** 2).mean()))


def design(f, step, hist):
    X = f[:, 1:step + 1, :].reshape(len(f), -1) if hist else f[:, step, :]
    return X


def predict(fc, gc, ft, gt, steps, names, featn):
    out = {}
    for k, nm in enumerate(names):
        r = {}
        for hist in (False, True):
            Xc, Xt = design(fc, steps[k], hist), design(ft, steps[k], hist)
            keep = Xc.std(0) > 1e-10
            Xc, Xt = Xc[:, keep], Xt[:, keep]
            mu, sd = Xc.mean(0), Xc.std(0)
            Xc, Xt = (Xc - mu) / sd, (Xt - mu) / sd
            yc, yt = gc[:, k], gt[:, k]
            ym, ys = yc.mean(), yc.std()
            lin = LinearRegression().fit(Xc, (yc - ym) / ys)
            pt = lin.predict(Xt) * ys + ym
            r2 = 1 - ((yt - pt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
            sc = np.sign(yc) > 0
            maj = max(sc.mean(), 1 - sc.mean())
            maj_t = ((np.sign(yt) > 0) == (sc.mean() >= 0.5)).mean()
            lg = LogisticRegression(max_iter=2000).fit(Xc, sc) if 0 < sc.mean() < 1 else None
            acc = float((lg.predict(Xt) == (np.sign(yt) > 0)).mean()) if lg is not None else float(maj_t)
            mlp = MLPRegressor(hidden_layer_sizes=(16, 16), max_iter=3000, early_stopping=True, random_state=0, alpha=1e-3).fit(Xc, (yc - ym) / ys)
            nparam = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
            pm = mlp.predict(Xt) * ys + ym
            r2m = 1 - ((yt - pm) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
            key = 'hist' if hist else 'local'
            r[key] = dict(n_feat=int(keep.sum()), lin_r2_test=float(r2), lin_r2_calib=float(lin.score(Xc, (yc - ym) / ys)), lin_spearman_test=float(spearmanr(pt, yt)[0]),
                          sign_acc_test=acc, sign_majority_calib=float(maj), sign_majority_rule_test=float(maj_t), mlp_r2_test=float(r2m), mlp_params=int(nparam))
            if not hist:
                fk = [featn[j] for j in np.where(keep)[0]]
                r[key]['lin_coef_std'] = dict(zip(fk, lin.coef_.tolist()))
                r[key]['feat_spearman_test'] = {fk[j]: float(spearmanr(Xt[:, j], yt)[0]) for j in range(len(fk))}
                r['_scatter'] = (yt, pt)
        out[nm] = r
    return out


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    suffix = sys.argv[1] if len(sys.argv) > 1 else ''
    tags = sorted(p.name[:-len('_grads_trained.pt')] for p in RUNS.glob(f'*{suffix}_grads_trained.pt'))
    res = {}
    for tag in tags:
        R = dict()
        for at in ('trained', 'opt'):
            pth = RUNS / f'{tag}_grads_{at}.pt'
            if not pth.exists():
                continue
            d = torch.load(pth)
            gc, gt = d['calib']['grad'].double().numpy(), d['test']['grad'].double().numpy()
            fc, ft = d['calib']['feats'].double().numpy(), d['test']['feats'].double().numpy()
            pr = predict(fc, gc, ft, gt, d['steps'], d['names'], d['feats'])
            sc = {k: v.pop('_scatter') for k, v in pr.items()}
            R[at] = dict(names=d['names'], calib_obj=float(d['calib']['loss'].mean()) if d['calib']['mmd'] is None else d['calib']['mmd'], q1_calib=spread(gc), q1_test=spread(gt), q3=pr)
            fig, ax = plt.subplots(1, len(d['names']), figsize=(3 * len(d['names']), 2.6))
            for k, nm in enumerate(d['names']):
                ax[k].hist(gc[:, k], bins=60, color='#4c72b0')
                ax[k].axvline(0, color='k', lw=0.8)
                ax[k].axvline(gc[:, k].mean(), color='#c44e52', lw=1.2)
                ax[k].set_title(f'{nm} snr {abs(gc[:, k].mean()) / gc[:, k].std():.2f}', fontsize=8)
            fig.suptitle(f'{tag} per-sample dl/dC at {at} (calib; red = mean)', fontsize=9)
            fig.tight_layout()
            fig.savefig(FIGS / f'grad_spread_{tag}_{at}.png', dpi=110)
            plt.close(fig)
            fig, ax = plt.subplots(1, len(d['names']), figsize=(3 * len(d['names']), 2.8))
            for k, nm in enumerate(d['names']):
                yt, pt = sc[nm]
                ax[k].scatter(yt, pt, s=3, alpha=0.4)
                lo, hi = np.percentile(yt, [1, 99])
                ax[k].plot([lo, hi], [lo, hi], 'k', lw=0.8)
                ax[k].set_title(f"{nm} R2 {pr[nm]['local']['lin_r2_test']:.2f}", fontsize=8)
                ax[k].set_xlabel('actual (test)', fontsize=7)
            ax[0].set_ylabel('linear pred (local feats)', fontsize=7)
            fig.tight_layout()
            fig.savefig(FIGS / f'pred_scatter_{tag}_{at}.png', dpi=110)
            plt.close(fig)
        op = RUNS / f'{tag}_opt.json'
        if op.exists():
            o = json.load(open(op))
            R['q2_opt'] = {k: o[k] for k in ('c_opt', 'calib_obj_start', 'calib_obj_opt', 'gnorm_start', 'gnorm_opt', 'test_start', 'test_opt')} | dict(n_evals=len(o['log']))
        q4 = {}
        for arm in ('open', 'closed'):
            pth = RUNS / f'{tag}_cl_{arm}.json'
            if pth.exists():
                c = json.load(open(pth))
                q4[arm] = {k: c[k] for k in ('iters', 'best_it', 'val_open', 'val_best', 'test_openloop', 'test_fit', 'calib_openloop', 'calib_fit', 'a', 'B')}
        pth = RUNS / f'{tag}_oracle.pt'
        if pth.exists():
            o = torch.load(pth)
            q4['oracle'] = dict(n=len(o['open']), steps=o['steps'], test_open_subset=float(o['open'].mean()), test_oracle_subset=float(o['best'].mean()),
                                rel_gain=float(1 - o['best'].mean() / o['open'].mean()), hist=o['hist'])
        R['q4'] = q4
        if q4:
            key = 'mmd' if 'mmd' in tag else 'mse'
            lab, val = ['C* open-loop'], [next(iter(q4.values()))['test_openloop'][key] if 'open' in q4 or 'closed' in q4 else q4['oracle']['test_open_subset']]
            for arm in ('open', 'closed'):
                if arm in q4:
                    lab.append('open refit (a)' if arm == 'open' else 'closed loop (a+B phi)')
                    val.append(q4[arm]['test_fit'][key])
            if 'oracle' in q4:
                lab += ['C* (oracle subset)', 'per-sample oracle']
                val += [q4['oracle']['test_open_subset'], q4['oracle']['test_oracle_subset']]
            fig, ax = plt.subplots(figsize=(1.4 * len(lab) + 1, 3))
            ax.bar(range(len(lab)), val, color=['#8c8c8c', '#4c72b0', '#dd8452', '#8c8c8c', '#55a868'][:len(lab)])
            ax.set_xticks(range(len(lab)), lab, fontsize=7, rotation=15)
            ax.set_ylabel(f'held-out test {key}')
            ax.set_title(tag, fontsize=9)
            fig.tight_layout()
            fig.savefig(FIGS / f'q4_bars_{tag}.png', dpi=110)
            plt.close(fig)
        res[tag] = R
        print(tag, 'done', flush=True)
    json.dump(res, open(FB / f'results{suffix}.json', 'w'), indent=1)
    lines = ['tag | at | ratio ||mean g||/mean||g|| | var frac | max SNR | best local lin R2 test | best hist lin R2 | best MLP R2 | sign acc (maj) | Q4 test: C* / open refit / closed / oracle(subset C* -> oracle)']
    for tag, R in res.items():
        for at in ('trained', 'opt'):
            if at not in R:
                continue
            q1, q3 = R[at]['q1_calib'], R[at]['q3']
            nm = max(q3, key=lambda k: q3[k]['local']['lin_r2_test'])
            q4 = R['q4']
            key = 'mmd' if 'mmd' in tag else 'mse'
            q4s = ' / '.join(f"{q4[a]['test_fit'][key]:.4g}" if a in q4 else '-' for a in ('open', 'closed'))
            q4s = (f"{q4['closed']['test_openloop'][key]:.4g} / " if 'closed' in q4 else '- / ') + q4s
            if 'oracle' in q4:
                q4s += f" / {q4['oracle']['test_open_subset']:.4g} -> {q4['oracle']['test_oracle_subset']:.4g}"
            lines.append(f"{tag} | {at} | {q1['ratio']:.3f} | {q1['var_fraction']:.3f} | {max(q1['snr']):.2f} | {nm} {q3[nm]['local']['lin_r2_test']:.3f} | "
                         f"{max(v['hist']['lin_r2_test'] for v in q3.values()):.3f} | {max(max(v['local']['mlp_r2_test'], v['hist']['mlp_r2_test']) for v in q3.values()):.3f} | "
                         f"{np.mean([v['local']['sign_acc_test'] for v in q3.values()]):.3f} ({np.mean([v['local']['sign_majority_rule_test'] for v in q3.values()]):.3f}) | {q4s}")
    open(FB / f'summary{suffix}.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
