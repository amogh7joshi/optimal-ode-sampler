"""Build docs/REGISTRY.csv and docs/REGISTRY.md from the tracker datasets and the D0 audit tables.

Documentation only: reads CSV/JSON files, writes the two registry files (temp name, then mv).
No run values live in this script; every number is read from the files at run time.
Run from the repo root:  python results/experiments/integrity_d0/scripts/build_registry.py
"""
import csv, glob, math, os, re, sys
from collections import Counter, defaultdict
import pandas as pd

ROOT = os.getcwd()
EXP = 'results/experiments/'
U = 'unknown'
COLS = ['row_id', 'plain_name', 'claim', 'feeds', 'model', 'nfe', 'method', 'cost', 'control_space', 'endpoint', 'cfg',
        'seeds', 'value', 'sd', 'metric', 'protocol', 'control_files', 'results_files', 'code_commit', 'internal_names',
        'status', 'superseded_by', 'notes']


def rd(p):
    return pd.read_csv(p)


def nn(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def fv(x):
    return format(float(x), '.6g') if nn(x) else ''


def S(x, default=''):
    return str(x) if nn(x) else default


def ex(pattern):
    """existing files (relative to repo root) matching a glob under results/experiments"""
    return sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, EXP, pattern)))


def exj(pattern):
    r = ex(pattern)
    return '; '.join(r) if r else 'none found on disk'


# ---------------------------------------------------------------- vocabulary
MODEL = {'sit': 'SiT-XL/2 on ImageNet-256 (latent flow model)', 'flowdcn': 'FlowDCN-XL on ImageNet-256 (latent flow model)',
         'edm2': 'EDM2-S on ImageNet-512 (latent diffusion model)', 'cifar10': 'EDM on CIFAR-10 (unconditional)',
         'ffhq': 'EDM on FFHQ-64 (unconditional)', 'afhqv2': 'EDM on AFHQv2-64 (unconditional)'}
MSHORT = {'sit': 'SiT-XL/2', 'flowdcn': 'FlowDCN-XL', 'edm2': 'EDM2-S', 'cifar10': 'CIFAR-10 EDM', 'ffhq': 'FFHQ-64 EDM', 'afhqv2': 'AFHQv2-64 EDM'}
CFGM = {'sit': 'classifier-free guidance 1.375 (all 4 latent channels)', 'flowdcn': 'classifier-free guidance 1.375 (all 4 latent channels)',
        'edm2': 'autoguidance weight 1.4 (guidance preset tuned for FID)', 'cifar10': 'unconditional (no guidance)',
        'ffhq': 'unconditional (no guidance)', 'afhqv2': 'unconditional (no guidance)'}
PROTO50 = {'sit': 'FID-50k, 50k fixed noises (generator seed 20, class label = index mod 1000), ADM evaluator, ImageNet-256 reference statistics (ADM reference)',
           'flowdcn': 'FID-50k, 50k fixed noises (generator seed 20, class label = index mod 1000), ADM evaluator, ImageNet-256 reference statistics (ADM reference)',
           'edm2': 'FID-50k, eval noise seeds 0-49999, autoguidance 1.4, EDM2 Inception statistics vs ImageNet-512 reference (not the ADM protocol)',
           'cifar10': 'FID-50k, eval noise seeds 0-49999, EDM Inception statistics vs dataset reference (not ADM)',
           'ffhq': 'FID-50k, eval noise seeds 0-49999, EDM Inception statistics vs dataset reference (not ADM)',
           'afhqv2': 'FID-50k, eval noise seeds 0-49999, EDM Inception statistics vs dataset reference (not ADM)'}
PROTO10 = {'sit': 'FID-10k, validation noise seeds 9000000-9009999, ADM evaluator, ImageNet-256 reference', 'edm2': 'FID-10k, validation noise seeds 9000000-9009999, EDM2 Inception statistics vs ImageNet-512 reference'}
BASE = {  # method_key -> plain words (abbreviations expanded only where the repo files or standard usage state it)
    'euler': 'Euler solver (training-free)', 'heun': 'Heun second-order solver (training-free)',
    'ab2': 'Adams-Bashforth 2-step solver (training-free)', 'ab3': 'Adams-Bashforth 3-step solver (training-free)',
    'ipndm': 'iPNDM improved pseudo-numerical multistep solver (training-free)',
    'ipndm_afs': 'iPNDM multistep solver with analytic first step, AFS (training-free)',
    'dpmpp2m': 'DPM-Solver++ 2M multistep solver (training-free)', 'dpmpp3m': 'DPM-Solver++ 3M multistep solver (training-free)',
    'unipc3': 'UniPC third-order unified predictor-corrector solver (training-free)',
    'dpmsolver_v3': 'DPM-Solver-v3, released coefficients (training-free at sampling time)',
    'gs': 'GS learned solver (baseline; official GAS-repository code)', 'gas': 'GAS learned solver (baseline; official GAS-repository code)',
    'ld3': 'LD3 learned time discretization (baseline)', 'gits': 'GITS searched time schedule with iPNDM (baseline)',
    'dss_released': 'DSS differentiable solver search, released coefficients (baseline)', 'dss_retrained': 'DSS differentiable solver search, retrained with the official recipe (baseline)',
    'dss_full_euler100': 'DSS differentiable solver search, full budget with an Euler-100 teacher substitute (baseline; tracker note: failed reproduction)',
    'dss_reduced': 'DSS differentiable solver search, reduced budget (~200 iterations) (baseline)', 'dss_equal_fixed': 'DSS differentiable solver search, equal budget, softmax-timedelta fix of the invalid port (baseline)',
    'bezierflow': 'BezierFlow learned Bezier time schedule (baseline)', 'amed_plugin': 'AMED plug-in (released coefficients) (baseline)',
    'amed_solver': 'AMED solver (released coefficients) (baseline)', 'amed_equal': 'AMED, equal training budget (25 GPU-min) (baseline)', 'amed_full': 'AMED, full recipe (baseline)',
    'gs_full': 'GS learned solver, full recipe (30k iterations) (baseline)', 'gas_full': 'GAS learned solver, full recipe (30k iterations) (baseline)',
    'gs_equal': 'GS learned solver, equal training budget (25 GPU-min) (baseline)', 'gas_equal': 'GAS learned solver, equal training budget (25 GPU-min) (baseline)',
    'ld3_equal': 'LD3 learned time discretization, equal budget (25 GPU-min) (baseline)', 'ld3_full': 'LD3 learned time discretization, full recipe, latent L2 (baseline)',
}
LEARNED = {'gs', 'gas', 'ld3', 'gits', 'dss_released', 'dss_retrained', 'dss_full_euler100', 'dss_reduced', 'dss_equal_fixed', 'bezierflow',
           'amed_plugin', 'amed_solver', 'amed_equal', 'amed_full', 'gs_full', 'gas_full', 'gs_equal', 'gas_equal', 'ld3_equal', 'ld3_full'}
SPACE = {'S1': 'S1 restricted-history', 'S2': 'S2 full-history', 'S3': 'S3 unrestricted-weights', 'S4': 'S4 unrestricted-causal'}
COSTW = {'mmd': 'MMD (maximum mean discrepancy, cubic kernel) between generated and teacher/reference samples in DINOv2 feature space',
         'mse': 'paired mean-squared error to the teacher sample', 'energy': 'energy distance between generated and reference samples in feature space',
         'feat_paired': 'paired distance in feature space to the teacher sample'}
FEATW = {'dino': 'DINOv2', 'inception': 'Inception', 'clip': 'CLIP'}
UNK_CLASS = {}  # unknown-field classes -> count, filled by uk()
rows = []
CK = {}
CURTAG = ['']


def uk(field, why, n=1):
    UNK_CLASS[(field, why)] = UNK_CLASS.get((field, why), 0) + n


def add(ck=None, sup=None, **kw):
    r = {c: '' for c in COLS}
    r.update(kw)
    r['code_commit'] = 'pre-git'
    for c in COLS:
        if r[c] == '' and c not in ('superseded_by', 'notes', 'sd', 'row_id'):
            r[c] = U
    r['_sup'] = sup
    r['_tag'] = kw.get('_tag') or CURTAG[0]
    r['_force'] = bool(kw.get('_force'))
    r['_ck'] = ck
    r['_v'] = kw.get('value')
    rows.append(r)
    if ck is not None and ck not in CK:
        CK[ck] = r
    return r


# ---------------------------------------------------------------- D0 lookup
d0 = rd(EXP + 'integrity_d0/part3_consistency.csv')
D0 = {}
for _, r in d0.iterrows():
    D0[(os.path.basename(r.tracker_dataset), r.tracker_row)] = r


def d0files(r, col):
    v = S(r[col])
    return '; '.join(EXP + p.strip() for p in v.split(';') if p.strip()) if v else ''


def names_from_controls(cf):
    return ', '.join(os.path.basename(p).replace('.json', '') for p in cf.split('; ') if p)


# ================================================================ 1. main benchmark
CURTAG[0]='main_benchmark.csv'
mb = rd('docs/tracker/main_benchmark.csv')
placeholders = Counter(mb[mb.status != 'done'].status)
for _, r in mb[mb.status == 'done'].iterrows():
    m, k, n, met = r.model_key, r.method_key, int(r.nfe), r.metric
    isfd = met.startswith('fd')
    ours = k in ('ours', 'ours_s1')
    key = f'{m}|{k}|{n}|fid50k'
    dr = D0.get(('main_benchmark.csv', key))
    ns = int(r.n_seeds) if nn(r.n_seeds) else None
    nm = f'{MSHORT[m]}, {n} steps'
    metric = 'FD-DINOv2 on 50k samples (Frechet distance in DINOv2 feature space; lower is better)' if isfd else 'FID-50k (Frechet Inception distance on 50k samples; lower is better)'
    proto = ('FD-DINOv2 on the same 50k samples as the FID-50k row; ' if isfd else '') + PROTO50[m]
    note = S(r.note)
    if k == 'ours':
        cand = 'finAs' if 'FINAL As' in note else ('finB' if 'FINAL B' in note else 'finA')
        costw = {'finB': 'MMD on DINOv2 CLS plus mean-patch features (FINAL B)', 'finA': 'MMD on DINOv2 CLS features only (FINAL A)',
                 'finAs': "MMD on DINOv2 CLS features only, first level a_0 also learned (FINAL A', free start)"}[cand]
        method = 'Ours: learned denoiser-tableau sampler, S2 full-history control space, free endpoint, EMA iterate'
        plain = f'Ours, {nm}, free endpoint, ' + ('MMD (CLS + mean patch)' if cand == 'finB' else 'MMD (CLS only)')
        cs, ep = 'S2 full-history', 'free'
        if dr is not None and nn(dr['sigma_N_mean(min-max)']):
            ep = 'free, learned sigma_N ' + str(dr['sigma_N_mean(min-max)'])
        feeds = 'Main results / Ours against the best baselines; Main results / Our sampler across models; Main results / benchmark table'
        cf = d0files(dr, 'control_files') if dr is not None else ''
        rf = d0files(dr, 'score_files') if dr is not None else S(r.source)
        if dr is None:
            uk('control_files', 'ours row not in D0 table')
        internal = names_from_controls(cf) if cf else f'{cand}_N{n}'
        seeds = f'{ns} calibration seeds (123, 124, 125)' if ns == 3 else f'{ns} seed(s)'
        cost = costw
        status = 'canonical'
    elif k == 'ours_s1':
        method = 'Ours, older version: learned sampler in the S1 restricted-history control space, fixed endpoint'
        plain = f'Ours (older S1 version), {nm}, fixed endpoint, MMD (CLS only)'
        cs, ep = 'S1 restricted-history', 'fixed (' + ('1e-5' if m in ('sit', 'flowdcn') else '0.002') + ')'
        cost = 'MMD on DINOv2 CLS features only'
        feeds = 'Main results / benchmark table (older "Ours, MMD only" rows)'
        cf = d0files(dr, 'control_files') if dr is not None else ''
        rf = d0files(dr, 'score_files') if dr is not None else S(r.source)
        internal = names_from_controls(cf) if cf else f'ours3_N{n}'
        seeds = f'{ns} seed(s) (calibration seed variants)'
        status = 'canonical'
    else:
        method = BASE[k]
        plain = f'{BASE[k].split(" (")[0].split(",")[0]}, {nm}'
        cs = 'n/a (baseline)'
        ep = "baseline's own schedule (not recorded in the tracker)"
        uk('endpoint', "baseline rows: endpoint is the baseline's own schedule, not recorded in the tracker", 1)
        cost = 'n/a (training-free solver)' if k not in LEARNED else "the baseline's own training loss (not recorded in the tracker)"
        if k in LEARNED:
            uk('cost', "learned-baseline rows: the baseline's own loss is not recorded in the tracker", 1)
        feeds = 'Main results / benchmark table; Ours against the best baselines (when it is the best baseline of its column)'
        cf = 'none (training-free solver)' if k not in LEARNED else 'unknown (learned baseline; D0 did not trace baseline controls)'
        if k in LEARNED:
            uk('control_files', 'learned-baseline controls not traced by D0 or the tracker', 1)
        rf = S(r.source)
        internal = f'{k}'
        seeds = f'{ns} run(s); seed ids unknown' if ns else 'unknown'
        status = 'canonical'
    ck = ('main', m, k, n, met)
    sup = None
    if 'superseded by full budget' in note:
        sup = ('main', m, 'dss_full_euler100', n, met)
    add(ck=ck, sup=sup, plain_name=plain + (' [FD-DINOv2]' if isfd else ''), claim='benchmark', feeds=feeds, model=MODEL[m], nfe=n,
        method=method, cost=cost, control_space=cs, endpoint=ep, cfg=CFGM[m], seeds=seeds, value=fv(r.value), sd=fv(r.sd), metric=metric,
        protocol=proto, control_files=cf, results_files=rf, internal_names=f'{k}_N{n}; ' + internal if k not in ('ours', 'ours_s1') else internal,
        status=status, notes=note + ('' if not nn(r.n_seeds) else ''), _force=bool(sup), _tag='main_benchmark.csv')

# ================================================================ 2. toy
CURTAG[0]='toy_w2.csv'
toy = rd('docs/tracker/toy_w2.csv')
for _, r in toy[toy.status == 'done'].iterrows():
    ds = f'{r.dataset} ({r.model_type} teacher)'
    isours = r.method_key == 'ours'
    folder = f'toy2d_src/toy_{r.dataset_key}_{r.model_type}' if r.run == 'current' else None
    cfiles = exj(f'{folder}/N4_s*.json') if (isours and folder) else ('none (training-free)' if r.group == 'training_free' else 'unknown')
    if r.group == 'learned_baseline' and not (isours):
        cfiles = exj(f'{folder}/{r.method_key}.ctl.json') if folder else 'unknown (frozen toy re-implementation)'
    runw = 'current run through src/ (our method plus official baseline code)' if r.run == 'current' else 'frozen simplified 2-D re-implementation (scripts unchanged, results/experiments/toy2d)'
    add(ck=('toy', r.run, r.dataset_key, r.model_type, r.method_key), plain_name=f'Toy {r.dataset}, {r.model_type} teacher, {r.method}, 4 steps ({r.run} run)',
        claim='benchmark', feeds='Toy examples / 2-D toy problems: W2 to data at 4 NFE', model=f'2-D toy: {ds}', nfe=int(r.nfe),
        method=f'{r.method} ({r.group.replace("_", " ")})', cost='Gaussian-kernel MMD on points' if isours else 'n/a (baseline)',
        control_space='S2 full-history (tableau; naming.md class T_S2)' if isours else 'n/a (baseline)',
        endpoint='free (a_N learned; naming.md T_S2 toy2d)' if isours else "baseline's own schedule",
        cfg='n/a (unconditional 2-D toy)', seeds=f'{int(float(str(r.n_eval).split(" x ")[0])) if " x " in str(r.n_eval) else 1} repeat(s)' if False else (str(r.n_eval) + ' evaluation samples (repeats x samples)'),
        value=fv(r.w2), sd=fv(r.w2_sd), metric='W2 (exact Wasserstein-2 distance, POT) between generated points and the data',
        protocol=f'{r.n_eval} generated points vs data points; W2 floor at this sample size {fv(r.floor_w2)}; sliced W2 {fv(r.sw2)}',
        control_files=cfiles, results_files=S(r.source), internal_names=f'{r.dataset_key}_{r.model_type}_{r.method_key}_{r.run}',
        status='canonical', notes=(S(r.note) + '; ' if nn(r.note) else '') + 'frozen and current toy runs are different code families, kept as separate canonical rows', _tag='toy')

# ================================================================ 3. endpoint summary
CURTAG[0]='endpoint_summary.csv'
ep = rd('docs/tracker/endpoint_summary.csv')
EPFEED = 'Experiments / Learned endpoint'
for _, r in ep.iterrows():
    m, n = r.model, int(r.nfe)
    stepm = 'step-matched' in str(r.budget)
    basenote = f'budget: {r.budget}' + (f'; diverged runs: {int(r.diverged)}' if int(r.diverged) else '') + ('; wall-clock budget runs at NFE >= 16 are under-trained per the tracker comments' if (n >= 16 and not stepm) else '')
    for which, col, arm, endp in [('free', 'fid10k_free', 'A1', 'free'), ('fixed', 'fid10k_fixed', 'A2', 'fixed'), ('free', 'fid50k_free', 'A1', 'free'), ('fixed', 'fid50k_fixed', 'A2', 'fixed')]:
        if not nn(r[col]):
            continue
        k50 = '50k' in col
        dr = D0.get(('endpoint_summary.csv', f'{m}|{n} ({col})'))
        cf = d0files(dr, 'control_files') if dr is not None else exj(f'endpoint/controls/{m}_N{n}_s*_{arm}*.json')
        rf = d0files(dr, 'score_files') if dr is not None else S(r.source)
        epw = 'free (learned sigma_N)' if endp == 'free' else ('fixed (' + ('1e-5' if m == 'sit' else '0.002') + ')')
        add(ck=('ep50', m, n, endp) if k50 else ('ep10', m, n, endp), plain_name=f'Ours, {MSHORT[m]}, {n} steps, {endp} endpoint, MMD, endpoint study ({"FID-50k" if k50 else "FID-10k"})',
            claim='unknown', feeds=EPFEED, model=MODEL[m], nfe=n, method=f'Ours: learned sampler, endpoint study arm {arm} ({endp} endpoint)',
            cost='MMD on DINOv2 CLS plus mean-patch features', control_space='S2 full-history', endpoint=epw, cfg=CFGM[m].split(' (')[0] if m != 'sit' else 'classifier-free guidance 1.375',
            seeds=f'{int(r.n_seeds)} calibration seeds (123, 124, 125)' if int(r.n_seeds) else 'none finished (all diverged)', value=fv(r[col]), sd='',
            metric='FID-50k' if k50 else 'FID-10k (validation noise)', protocol=(PROTO50[m] if k50 else PROTO10[m]), control_files=cf, results_files=rf,
            internal_names=f'{m}_N{n}_s123/124/125_{arm}' + ('_st600' if stepm else ''), status='canonical', notes=basenote + '; sd not in the tracker summary file', _tag='endpoint')
    if nn(r.sigma_mean):
        add(ck=('epsig', m, n), plain_name=f'Ours, {MSHORT[m]}, {n} steps, learned terminal noise level sigma_N (free endpoint)', claim='unknown', feeds=EPFEED,
            model=MODEL[m], nfe=n, method='Ours: learned sampler, free endpoint (arm A1)', cost='MMD on DINOv2 CLS plus mean-patch features', control_space='S2 full-history',
            endpoint='free', cfg=CFGM[m].split(' (')[0], seeds=f'{int(r.n_seeds)} calibration seeds', value=fv(r.sigma_mean), sd='', metric='learned terminal noise level sigma_N (mean over seeds)',
            protocol='read off the trained control files', control_files=exj(f'endpoint/controls/{m}_N{n}_s*_A1*.json'), results_files=S(r.source), internal_names=f'{m}|{n}',
            status='canonical', notes=f'range over seeds {fv(r.sigma_min)} to {fv(r.sigma_max)}; ' + basenote, _tag='endpoint')
    if nn(r.dJ_dsigma_fixed_mean):
        add(ck=('epdj', m, n), plain_name=f'Ours, {MSHORT[m]}, {n} steps, slope of the training cost with respect to sigma_N at the fixed endpoint', claim='unknown', feeds=EPFEED,
            model=MODEL[m], nfe=n, method='Ours: learned sampler, fixed endpoint (arm A2), endpoint sensitivity', cost='MMD on DINOv2 CLS plus mean-patch features', control_space='S2 full-history',
            endpoint='fixed', cfg=CFGM[m].split(' (')[0], seeds=f'{int(r.n_seeds)} calibration seeds', value=fv(r.dJ_dsigma_fixed_mean), sd='', metric='dJ/dsigma_N at the fixed endpoint (mean over seeds; cost J = training MMD)',
            protocol='endpoint_sensitivity.py on test noises (n = 256, per tracker comments)', control_files=exj(f'endpoint/controls/{m}_N{n}_s*_A2*.json'), results_files=S(r.source), internal_names=f'{m}|{n}',
            status='diagnostic-only', notes='sensitivity shown to diagnose the endpoint direction', _tag='endpoint')

# ================================================================ 4. expB
CURTAG[0]='expB.csv'
eb = rd('docs/tracker/expB.csv')
for _, r in eb.iterrows():
    m = r.model
    for col, met, pr in [('fid10k', 'FID-10k (validation noise)', PROTO10[m]), ('fd_dinov2_10k', 'FD-DINOv2 on 10k samples', 'FD-DINOv2 on the same 10k validation samples'), ('mmd_mean', 'training MMD cost (mean of 10 batches of 32)', 'MMD at the training kernel, mean of 10 batches of 32')]:
        add(ck=('expB', m, r.output, r.sigma, col), plain_name=f'Accurate-solver reference, {MSHORT[m]}, stopped at sigma {r.sigma:g}, output = {r.output}', claim='unknown', feeds=EPFEED + ' (accurate solver stopped at sigma)',
            model=MODEL[m], nfe=int(r.nfe), method=f'Reference sampler: {r.solver}, output taken as "{r.output}" at sigma {r.sigma:g} (no learning)', cost='n/a (no training)', control_space='n/a (no control)',
            endpoint=f'stopped at sigma {r.sigma:g}', cfg=CFGM[m].split(' (')[0], seeds='n/a (single deterministic reference sweep)', value=fv(r[col]), sd=fv(r.mmd_std) if col == 'mmd_mean' else '',
            metric=met, protocol=pr, control_files='none (no learned control)', results_files=S(r.source), internal_names=S(r.key), status='diagnostic-only',
            notes='Exp B reference sweep' + ('; SiT MMD in this table used validation labels index mod 1000 and is offset (tracker comment)' if (m == 'sit' and col == 'mmd_mean') else ''), _tag='expB')

# ================================================================ 5. cfg summary
CURTAG[0]='cfg_summary.csv'
cg = rd('docs/tracker/cfg_summary.csv')
for _, r in cg.iterrows():
    sp = r.space
    own = abs(r.cfg - r.eval_cfg) < 1e-9
    feeds = ('Experiments / Classifier-free guidance / ' + ('table D (S3 and S4)' if sp != 'S2' else ('tables A and B (own-CFG cells)' if own else 'table C (transfer)')))
    if sp != 'S2':
        feeds = 'Experiments / Control spaces S1-S4 and Classifier-free guidance table D'
    dr = D0.get(('cfg_summary.csv', f'{r.cfg}|{int(r.nfe)}|{r.objective}|{r.endpoint}|eval{r.eval_cfg}')) if sp == 'S2' else None  # the D0 key has no space: S3/S4 must not take S2 files
    ob = 'mmd' if r.objective == 'mmd' else 'mse'
    if dr is not None:
        cf, rf = d0files(dr, 'control_files'), d0files(dr, 'score_files')
    else:
        cf = exj(f'cfg_ablation/controls/*g{r.cfg}_N{int(r.nfe)}_{ob}_{sp}_s*.json') if sp != 'S2' else exj(f'cfg_ablation/controls/g{r.cfg}_N{int(r.nfe)}_{ob}_{r.endpoint}_s*.json')
        rf = exj(f'cfg_ablation/scores/g{r.cfg}_N{int(r.nfe)}_{ob}_{sp}_s*_at{r.eval_cfg}.json') if sp != 'S2' else S(r.source)
    base = dict(claim='unknown', feeds=feeds, model=MODEL['sit'], nfe=int(r.nfe), cost=COSTW[ob], control_space=SPACE[sp],
                endpoint=f'{r.endpoint}' + (' (1e-5)' if r.endpoint == 'fixed' else ''), cfg=f'trained at guidance {r.cfg}, evaluated at guidance {r.eval_cfg}',
                seeds=f'{int(r.n_seeds)} calibration seeds (123, 124, 125)', control_files=cf, results_files=rf, internal_names=S(r.key), status='canonical',
                notes=('transfer cell (trained and evaluated at different guidance)' if not own else '') + ('; part D of the CFG ablation (S3/S4), not in the D0 table' if sp != 'S2' else ''),
                method=f'Ours: learned sampler, {ob.upper()} objective' if ob == 'mmd' else 'Learned sampler trained with paired MSE to the teacher sample')
    nm = f'Ours, SiT-XL/2, {int(r.nfe)} steps, {r.endpoint} endpoint, {"MMD" if ob == "mmd" else "paired MSE"}, {SPACE[sp]}, trained at CFG {r.cfg}, evaluated at CFG {r.eval_cfg}'
    for col, sd, met, pr in [('fid', 'fid_sd', 'FID-50k', PROTO50['sit']), ('fd_dinov2', 'fd_sd', 'FD-DINOv2 on 50k samples', 'FD-DINOv2 on the same 50k samples; ' + PROTO50['sit'])]:
        if nn(r[col]):
            add(ck=('cfg', r.cfg, int(r.nfe), ob, r.endpoint, r.eval_cfg, sp, col), plain_name=nm + f' [{met}]', value=fv(r[col]), sd=fv(r[sd]), metric=met, protocol=pr, **base)
    for col, met in [('heldout_mmd', 'held-out training MMD (1000 test noises, own CFG)'), ('heldout_mse', 'held-out paired MSE (1000 test noises, own CFG)'), ('t_N', 'learned terminal time t_N')]:
        if nn(r[col]):
            b2 = dict(base); b2['status'] = 'canonical'
            add(ck=('cfg', r.cfg, int(r.nfe), ob, r.endpoint, r.eval_cfg, sp, col), plain_name=nm + f' [{met}]', value=fv(r[col]), sd='', metric=met, protocol='analysis on held-out test noises (analyze_control.py)' if col != 't_N' else 'read off the trained control files', **b2)

# ================================================================ 6. refree
CURTAG[0]='refree_pass.csv'
rf_ = rd('docs/tracker/refree_pass.csv')
KW = {'latent_gauss': 'Gaussian kernel on noised latents', 'dino_gauss': 'Gaussian kernel on DINOv2 features', 'dino_cubic': 'cubic kernel on DINOv2 features (the training kernel)'}
for _, r in rf_.iterrows():
    m = r.model
    for col, met in [('spearman', 'Spearman rank correlation of K with FID across 7 samplers'), ('floor_ratio', 'K(reference) / K(Euler, 4 NFE) floor ratio')]:
        if nn(r[col]):
            add(ck=('refree', m, r.sigma, r.kernel, col), plain_name=f'Reference-free cost test, {MSHORT[m]}, noise level sigma {r.sigma:g}, {KW[r.kernel]}: {met.split(" of")[0] if col=="spearman" else "floor ratio"}',
                claim='unknown', feeds='Experiments / Reference-free distribution cost', model=MODEL[m], nfe='unknown', method='Reference-free statistic K = mean over pairs of residual inner products times a kernel (no reference samples); evaluates 7 existing samplers',
                cost=KW[r.kernel], control_space='n/a (ranks existing samplers)', endpoint='unknown', cfg=CFGM[m].split(' (')[0], seeds='single run per sampler (seed-123 endpoint-study controls for ours, per D0)', value=fv(r[col]), sd='',
                metric=met, protocol='no training; K from fresh noise at fixed sigma; pass = Spearman >= 0.9 and floor ratio < 0.1', control_files=exj(f'endpoint/controls/{m}_N*_s123_A*.json'), results_files=S(r.source),
                internal_names=S(r.key), status='diagnostic-only',
                notes=f'verdict {r.verdict}; ours4 separates from reference: {r.ours4_vs_ref_separates}; from DPM-Solver++: {r.ours4_vs_dpm_separates}' + (f'; floor note: {r.floor_note}' if nn(r.floor_note) else '') + '; the FIDs it ranks are seed-123 single runs of the endpoint study (D0)', _tag='refree')
            uk('nfe', 'refree rows rank several samplers at mixed NFE (not one NFE per row)', 0)

# ================================================================ 7. cost / feature ablation
CURTAG[0]='cost_feature_ablation/tracker_summary.csv'
cf_ = rd('results/experiments/cost_feature_ablation/tracker_summary.csv')
CFF = 'Experiments / Cost class and feature space'
for _, r in cf_.iterrows():
    m = r.model
    if r.part == 'ref':
        add(ck=('cfref', m, int(r.nfe)), plain_name=f'Euler solver reference, {MSHORT[m]}, {int(r.nfe)} steps [FID-50k]', claim='unknown', feeds=CFF, model=MODEL[m], nfe=int(r.nfe), method='Euler solver (training-free)', cost='n/a', control_space='n/a',
            endpoint="solver's own schedule", cfg=CFGM[m].split(' (')[0], seeds='deterministic', value=fv(r.fid), sd='', metric='FID-50k', protocol=PROTO50[m], control_files='none (training-free)', results_files='results/experiments/cost_feature_ablation/tracker_summary.csv',
            internal_names=S(r.key), status='canonical', notes='re-quote of the Euler baseline; see main benchmark', sup=('main', m, 'euler', int(r.nfe), 'fid50k') if m in ('sit', 'edm2') else None)
        continue
    dr = D0.get(('tracker_summary.csv', None))
    dr = None
    for kk, vv in D0.items():
        if kk[0] == 'tracker_summary.csv' and vv.tracker_dataset.startswith('cost_feature') and vv.model == m and int(vv.nfe) == int(r.nfe) and kk[1] == f'{m}|{r.part}|{r.cost} {r.cost_name}|{r.features}|{r.target}|{r.endpoint}|{int(r.nfe)}':
            dr = vv
    cf = d0files(dr, 'control_files') if dr is not None else exj(f'cost_feature_ablation/controls/{m}*{r.cost}*N{int(r.nfe)}*.json')
    rf = d0files(dr, 'score_files') if dr is not None else 'results/experiments/cost_feature_ablation/tracker_summary.csv'
    reused = bool(r.reused)
    sup = None
    if reused:
        if m == 'edm2':
            sup = ('ep50', m, int(r.nfe), r.endpoint)
        else:
            sup = ('cfg', 1.375, int(r.nfe), 'mse' if r.cost_name == 'mse' else 'mmd', r.endpoint, 1.375, 'S2', 'fid')
    cost = f'{COSTW.get(r.cost_name, r.cost_name).replace(" in DINOv2 feature space", " in the feature space named below")}; features: {FEATW.get(r.features, r.features)}; target: {"teacher reference samples" if r.target == "reference" else "real data"}'
    nm = f'Ours, {MSHORT[m]}, {int(r.nfe)} steps, {r.endpoint} endpoint, cost {r.cost_name} on {FEATW.get(r.features, r.features)} features, target {r.target} (part {r.part})'
    base = dict(claim='unknown', feeds=CFF, model=MODEL[m], nfe=int(r.nfe), method=f'Ours: learned sampler, cost arm {r.cost} ({r.cost_name})', cost=cost, control_space='S2 full-history', endpoint=r.endpoint + (' (learned sigma_N mean ' + fv(r.sigma) + ')' if r.endpoint == 'free' else ''),
                cfg=CFGM[m].split(' (')[0] if m == 'edm2' else 'classifier-free guidance 1.375', seeds=f'{int(r.n_seeds)} calibration seeds (123, 124, 125)', control_files=cf, results_files=rf, internal_names=S(r.key), status='canonical',
                notes=('re-quote of existing controls (reused = True); ' if reused else '') + f'contamination flag in the tracker: {r.contamination}; GPU minutes per run {fv(r.gpu_min)}')
    add(ck=('cf', S(r.key), 'fid'), sup=sup, plain_name=nm + ' [FID-50k]', value=fv(r.fid), sd=fv(r.fid_sd), metric='FID-50k', protocol=PROTO50[m] + (' (FID is contaminated for the Inception feature arm, per tracker flag)' if 'FID contaminated' in S(r.contamination) else ''), **base)
    add(ck=('cf', S(r.key), 'fd'), sup=sup and (sup[:-1] + ('fd_dinov2',)) if sup and sup[0] == 'cfg' else None, plain_name=nm + ' [FD-DINOv2]', value=fv(r.fd), sd=fv(r.fd_sd), metric='FD-DINOv2 on 50k samples' + (' (contaminated per tracker flag)' if 'FD-DINOv2 contaminated' in S(r.contamination) else ''), protocol='FD-DINOv2 on the same 50k samples; ' + PROTO50[m], **base)
    if nn(r.held_mmd):
        add(ck=('cf', S(r.key), 'held'), plain_name=nm + ' [held-out MMD]', value=fv(r.held_mmd), sd=fv(r.held_mmd_sd), metric='held-out training MMD', protocol='held-out test noises', **base)
    if nn(r.free_minus_fixed):
        add(ck=('cf', S(r.key), 'fmf'), plain_name=nm + ' [FID free minus fixed]', value=fv(r.free_minus_fixed), sd=fv(r.free_minus_fixed_sd), metric='FID-50k difference, free endpoint minus fixed endpoint (derived)', protocol=PROTO50[m], **base)

# ================================================================ 8. pixel gap
CURTAG[0]='pixel_gap/* (tracker_summary, tracker_sensitivity, pixel_table, objective_resolution, d2_rerun_curve, overnight, overnight_d1)'
PG = 'Pixel-space models / Pixel-space gap to GAS and GS'
pg = rd('results/experiments/pixel_gap/tracker_summary.csv')
PGM = {'GAS': 'gas', 'GS': 'gs', 'iPNDM_AFS': 'ipndm_afs', 'ours_FINAL': 'ours'}
for _, r in pg.iterrows():
    if r.status != 'done':
        placeholders['pixel_gap:' + str(r.status)] += 1
        continue
    ds, n, arm = r.dataset, int(r.nfe), r.arm
    ro = arm.startswith('ro_')
    ref = arm.startswith('ref_')
    dr = D0.get(('tracker_summary.csv', r.key)) if not ref and not ro else None
    for kk, vv in D0.items():
        if kk[0] == 'tracker_summary.csv' and vv.tracker_dataset.startswith('pixel_gap/t') and kk[1] == r.key:
            dr = vv
    if ro:
        stem = f'{ds}_{arm[3:].split("_")[0]}_N{n}_' + arm.split('_', 2)[2]
        cf = exj(f'pixel_gap/readoff/{stem}.json'); rf = exj(f'pixel_gap/readoff/{stem}_50k.json')
    elif ref:
        cf, rf = 'none in pixel_gap (re-quoted benchmark value)', 'results/experiments/pixel_gap/results.csv'
    elif dr is not None:
        cf, rf = d0files(dr, 'control_files'), d0files(dr, 'score_files')
    else:
        cf, rf = exj(f'pixel_gap/controls/{ds}_{arm}_N{n}_s*.json'), exj(f'pixel_gap/scores/{ds}_{arm}_N{n}_s*_50k.json')
    base = dict(claim='unknown', feeds=PG, model=MODEL[ds], nfe=n, cfg='unconditional (no guidance)', control_files=cf, results_files=rf, internal_names=S(r.key), code_commit='pre-git')
    ck = ('pg', ds, n, arm)
    if ref:
        sup_main = ('main', ds, PGM.get(arm[4:], None), n)
        method = f'{r.label} (re-quote of a main-benchmark value)'
        cost, cs, endp = 'see main benchmark', 'see main benchmark', 'see main benchmark'
    elif ro:
        method = f'{r.label}: released solver coefficients read into our tableau family and evaluated'
        cost, cs, endp = 'n/a (released solver, no training here)', 'S2 full-history tableau (read-off)', 'read off the released solver'
    else:
        method = f'Ours, current code, variant: {r.label} ({r.group})'
        cost = {'vgg16': 'MMD on VGG16 features', 'oldvgg': 'MMD on VGG16 features (old pipeline)', 'sslr18': 'MMD on SimCLR ResNet-18 features (32 px)', 'lpips': 'paired LPIPS to the teacher sample', 'lpipsmmd': 'paired LPIPS plus MMD on DINOv2 features'}.get(arm, 'MMD on DINOv2 features')
        cs = 'tableau path (S2 full-history), 5800 steps, batch 32' if arm != 'b256' else 'tableau path (S2 full-history), batch 256'
        endp = 'free (a_N learned, init 0.002)'
    stat = 'diagnostic-only' if ro else 'canonical'
    note = f'step group: {r.group}'
    if arm == 'oldvgg':
        note += '; D0: the three control files named in the tracker do not exist (untraced); score values only in pixel_gap/results.csv'
    if ro:
        note += '; diagnostic: released solver read into our family'
    seeds = f'{int(r.n_seeds)} run(s)' if nn(r.n_seeds) else 'unknown'
    nm = f'{MSHORT[ds]}, {n} steps, {r.label}'
    mm = [('fid_mean', 'fid_sd', 'FID-50k', PROTO50[ds], 'fid'), ('fd_mean', None, 'FD-DINOv2 on 50k samples', 'FD-DINOv2 on the same 50k samples; ' + PROTO50[ds], 'fd'),
          ('gap_to_gas', None, 'FID-50k gap to released GAS (derived)', 'difference of FID-50k values', 'gap'), ('share_closed', None, 'share of the base-to-GAS FID gap closed (derived, fraction)', 'derived from FID-50k values', 'share')]
    for col, sdc, met, pr, tag in mm:
        if not nn(r[col]):
            continue
        sup = None
        if ref and tag in ('fid', 'fd'):
            mk = PGM.get(arm[4:])
            if mk:
                sup = ('main', ds, mk, n, 'fid50k' if tag == 'fid' else 'fd_dinov2_50k')
        add(ck=('pg', ds, n, arm, tag), sup=sup, plain_name=nm + f' [{met.split(" (")[0]}]', method=method, cost=cost if not ref else 'see main benchmark', control_space=cs, endpoint=endp, seeds=seeds, value=fv(r[col]), sd=fv(r[sdc]) if sdc else '', metric=met, protocol=pr, status=stat,
            notes=note, **{k: v for k, v in base.items() if k != 'code_commit'})

# pixel_gap sensitivity
for _, r in rd('results/experiments/pixel_gap/tracker_sensitivity.csv').iterrows():
    ds = r.dataset
    for col, met in [('J', 'training cost J (MMD) of the base sampler'), ('dlogJ_dlam', 'derivative of log J along the AFS interpolation'), ('fd_h001', 'finite-difference derivative of J (h = 0.01)'), ('dJ_dlam', 'derivative of J along the interpolation'), ('J_afs', 'training cost J with the analytic first step'), ('afs_cost_increase', 'relative cost increase from the analytic first step')]:
        if nn(r[col]):
            add(ck=('pgsens', r.key, col), plain_name=f'Pixel-gap sensitivity, {MSHORT[ds]}, 4 steps, seed {int(r.seed)}: {met}', claim='unknown', feeds=PG + ' (sensitivity table)', model=MODEL[ds], nfe=4, method='Ours, current code (base) and with analytic first step (AFS); sensitivity of the cost',
                cost='MMD on DINOv2 features', control_space='tableau path (S2 full-history)', endpoint='free', cfg='unconditional (no guidance)', seeds=f'seed {int(r.seed)}', value=fv(r[col]), sd='', metric=met, protocol='held-out cost on test noises',
                control_files=exj(f'pixel_gap/controls/{ds}_base_N4_s{int(r.seed)}.json'), results_files='results/experiments/pixel_gap/tracker_sensitivity.csv', internal_names=S(r.key), status='diagnostic-only', notes='sensitivity table; definitions of the columns are not documented in the file (meaning of dlam inferred from column names only)')
            uk('notes', 'meaning of lambda in tracker_sensitivity.csv columns not documented in files', 0)

# pixel_table
for _, r in rd('results/experiments/pixel_gap/replicate/pixel_table.csv').iterrows():
    ds, n = r.dataset, int(r.nfe)
    base = dict(claim='unknown', feeds=PG + ' (pixel table)', model=MODEL[ds], nfe=n, cfg='unconditional (no guidance)', internal_names=S(r.key), results_files='results/experiments/pixel_gap/replicate/pixel_table.csv')
    old_src = 'ours_FINAL' if 'benchmark' in S(r.ours_old_source) else 'base'
    if old_src == 'base':
        sup = ('pg', ds, n, 'base', 'fid')
    else:
        sup = ('main', ds, 'ours', n, 'fid50k')
    add(sup=sup, plain_name=f'{MSHORT[ds]}, {n} steps, ours (old code) [pixel table]', method='Ours, current code, recipe B tableau path', cost='MMD on DINOv2 features', control_space='tableau path (S2 full-history)', endpoint='free', seeds='3 calibration seeds', value=fv(r.ours_old), sd=fv(r.ours_old_sd), metric='FID-50k',
        protocol=PROTO50[ds], control_files='see the original row', status='canonical', notes=f'source: {r.ours_old_source}; re-quote', **base)
    if nn(r.ours_b4):
        add(plain_name=f'{MSHORT[ds]}, {n} steps, ours with relaxed energy-distance objective B4 [pixel table]', method='Ours, relaxed family B4: free evaluation levels, free rows, analytic first step (NOT recipe B)', cost='energy distance on DINOv2 + SimCLR features, 10k bank',
            control_space='relaxed (free s, free rows, signed a_N)', endpoint='free', seeds=S(r.ours_b4_seeds) + ' (seeds 123/124/125)', value=fv(r.ours_b4), sd=fv(r.ours_b4_sd), metric='FID-50k', protocol=PROTO50[ds],
            control_files=exj('pixel_gap/overnight/controls/B4_energy_bank10k_dinossl*.json') if ds == 'cifar10' else 'unknown', results_files=base['results_files'] + '; results/experiments/pixel_gap/overnight/overnight.csv', status='diagnostic-only',
            notes='relaxed objective, not recipe B (D0: relaxed rows have free row sums and signed a_N)', **{k: v for k, v in base.items() if k != 'results_files'})
        if nn(r.b4_share_closed):
            add(plain_name=f'{MSHORT[ds]}, {n} steps, share of the base-to-GAS FID gap closed by B4 [pixel table]', method='derived from the B4 and base FID values', cost='see B4 row', control_space='relaxed', endpoint='free', seeds='3 seeds', value=fv(r.b4_share_closed), sd='',
                metric='share of the base-to-GAS FID gap closed (derived, fraction)', protocol='derived', control_files='see B4 row', status='diagnostic-only', notes='derived number', **base)
    for col, mk, lab in [('gas', 'gas', 'GAS (released)'), ('gs', 'gs', 'GS (released)'), ('ipndm_afs', 'ipndm_afs', 'iPNDM with analytic first step')]:
        if nn(r[col]):
            add(sup=('main', ds, mk, n, 'fid50k'), plain_name=f'{MSHORT[ds]}, {n} steps, {lab} [pixel table]', method=BASE[mk], cost='see main benchmark', control_space='n/a (baseline)', endpoint="baseline's own schedule", seeds='1 run', value=fv(r[col]), sd='', metric='FID-50k', protocol=PROTO50[ds],
                control_files='see the main-benchmark row', status='canonical', notes='re-quote of the main-benchmark baseline value', **base)

# objective resolution
for _, r in rd('results/experiments/pixel_gap/replicate/objective_resolution.csv').iterrows():
    ds, n = r.dataset, int(r.nfe)
    key = S(r.key)
    isb4 = key.startswith('B4_')
    stem = key
    base = dict(claim='unknown', feeds=PG + ' (objective resolution)', model=MODEL[ds], nfe=n, cfg='unconditional (no guidance)', seeds='one control', control_files=exj('pixel_gap/overnight/controls/' + stem + '.json') if isb4 else exj('pixel_gap/readoff/' + key.replace('cifar10_', 'cifar10_') + '.json'),
                internal_names=key, results_files='results/experiments/pixel_gap/replicate/objective_resolution.csv', method=(S(r.label) + ' (relaxed B4 family)') if isb4 else S(r.label) + ': released solver read into our family', cost='energy distance on DINOv2 + SimCLR features' if isb4 else 'n/a', control_space='relaxed' if isb4 else 'read-off tableau', endpoint='free' if isb4 else 'read off')
    add(plain_name=f'CIFAR-10, 4 steps, {r.label}: training objective resolution (mean over batches)', value=fv(r.objective_mean), sd=fv(r.objective_sd), metric='held-out training objective (mean over batches)', protocol='held-out batches', status='diagnostic-only',
        notes=f'paired difference vs GAS {fv(r.paired_diff_vs_gas)} (se {fv(r.paired_se)}, t {fv(r.t)})', **base)
    sup = ('on', 'B4_energy_bank10k_dinossl' + ('' if key == 'B4_energy_bank10k_dinossl' else key[len('B4_energy_bank10k_dinossl'):]), 'fid50k') if isb4 else ('pg', ds, n, 'ro_' + key.split('_')[1] + '_readoff', 'fid')
    add(sup=sup, plain_name=f'CIFAR-10, 4 steps, {r.label} [FID-50k, re-quote]', value=fv(r.fid50k), sd='', metric='FID-50k', protocol=PROTO50[ds], status='canonical', notes='re-quote of the value in the overnight table / pixel-gap read-off row', **base)

# d2 rerun curve
for _, r in rd('results/experiments/pixel_gap/replicate/d2_rerun_curve.csv').iterrows():
    for col, met, pr in [('val_objective', 'validation training objective at the checkpoint', 'validation batches'), ('fid10k', 'FID-10k (validation noise) at the checkpoint', 'FID-10k, validation noise seeds 9000000-9009999, dataset reference')]:
        add(plain_name=f'CIFAR-10, 4 steps, D2 rerun (initialised from the released GAS sampler), step {int(r.step)}: {met}', claim='unknown', feeds=PG + ' (D2 rerun curve)', model=MODEL['cifar10'], nfe=4,
            method='Relaxed sampler initialised from the released GAS solver (diagnostic init), rerun with the B4 configuration', cost='see the sbatch file', control_space='relaxed (free s, free rows, signed a_N)', endpoint='free',
            cfg='unconditional (no guidance)', seeds='seed 123', value=fv(r[col]), sd='', metric=met, protocol=pr, control_files=exj('pixel_gap/overnight/controls/D2r_gasinit_B4cfg_lr0.5' + ('.json' if int(r.step) in (0, 5800) else f'_step{int(r.step)}.json')), results_files='results/experiments/pixel_gap/replicate/d2_rerun_curve.csv',
            internal_names=f'D2r_gasinit_B4cfg_lr0.5 step {int(r.step)}', status='diagnostic-only', notes='training-curve checkpoint; warm start from a released solver is a diagnostic only')

# overnight
for _, r in rd('results/experiments/pixel_gap/overnight/overnight.csv').iterrows():
    n = int(r.nfe)
    base = dict(claim='unknown', feeds=PG + ' (overnight configs)', model=MODEL['sit'] if r.stage == 'SIT' else MODEL['cifar10'], nfe=n, method=f'Relaxed-family experiment {r.stage}: {r.family}, init {r.init}', cost=f'{r.objective} objective (config {r.config})', control_space=S(r.family), endpoint='free (a_N signed in relaxed rows)',
                cfg='classifier-free guidance 1.375' if r.stage == 'SIT' else 'unconditional (no guidance)', seeds=f'seed {int(r.seed)}', control_files=exj('pixel_gap/overnight/controls/' + r.config + '.json'), results_files='results/experiments/pixel_gap/overnight/overnight.csv', internal_names=S(r.config), status='diagnostic-only',
                notes=('DIAGNOSTIC-ONLY flag set in file (released-solver init); ' if bool(r.diagnostic_only) else '') + f'learning-rate scale {fv(r.lr_scale)}; steps {int(r.steps)}; batch {int(r.batch)}')
    for col, met, pr in [('fid10k', 'FID-10k (validation noise)', 'FID-10k, validation noise seeds 9000000-9009999, dataset reference'), ('fid50k', 'FID-50k', PROTO50['cifar10']), ('val_cost', 'validation training cost at the end of training', 'validation batches')]:
        if nn(r[col]):
            add(ck=('on', S(r.config), col), plain_name=f'{"SiT-XL/2" if r.stage == "SIT" else "CIFAR-10"}, {n} steps, overnight config {r.config}: {met}', value=fv(r[col]), sd='', metric=met, protocol=pr, **base)
for _, r in rd('results/experiments/pixel_gap/overnight/overnight_d1.csv').iterrows():
    for col, sdc, met in [('mmd_mean', 'mmd_sd', 'held-out MMD (mean over batches)'), ('energy_mean', 'energy_sd', 'held-out energy distance (mean over batches)'), ('fid10k', None, 'FID-10k (validation noise)')]:
        if nn(r[col]):
            add(plain_name=f'CIFAR-10, 4 steps, overnight D1 comparison, {r.label}: {met}', claim='unknown', feeds=PG + ' (overnight D1 table)', model=MODEL['cifar10'], nfe=4, method=S(r.label), cost='see label', control_space='see label', endpoint='unknown', cfg='unconditional (no guidance)',
                seeds='see label', value=fv(r[col]), sd=fv(r[sdc]) if sdc else '', metric=met, protocol='held-out batches' if sdc else 'FID-10k, validation noise seeds 9000000-9009999, dataset reference', control_files=exj('pixel_gap/overnight/controls/' + S(r.key) + '.json') if 'cifar10_base' in S(r.key) or S(r.key).startswith('A4') or S(r.key).startswith('B2') else exj('pixel_gap/readoff/' + S(r.key) + '*.json'),
                results_files='results/experiments/pixel_gap/overnight/overnight_d1.csv', internal_names=S(r.key), status='diagnostic-only', notes='overnight D1 diagnostic comparison')

# ================================================================ resolve supersession
def close(a, b):
    try:
        a, b = float(a), float(b)
    except Exception:
        return False
    return abs(a - b) <= max(0.0011, 1e-3 * abs(b))


for i, r in enumerate(rows):
    r['row_id'] = f'R{i + 1:04d}'
mism = []
for r in rows:
    s = r.get('_sup')
    if s and s in CK and CK[s] is not r:
        t = CK[s]
        if r.get('_force') or close(r['value'], t['value']):
            r['status'] = 'superseded'
            r['superseded_by'] = t['row_id']
        else:
            r['notes'] = (r['notes'] + '; ' if r['notes'] else '') + f'expected re-quote of {t["row_id"]} but values differ ({r["value"]} vs {t["value"]}); kept canonical'
            mism.append((r['row_id'], t['row_id']))
    elif s and s not in CK:
        r['notes'] = (r['notes'] + '; ' if r['notes'] else '') + 'no matching original row found among the registry rows'
# status override for diagnostic sources that carry canonical duplicates already handled above

with open('docs/.REGISTRY.csv.tmp', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow(r)
os.replace('docs/.REGISTRY.csv.tmp', 'docs/REGISTRY.csv')

# ================================================================ markdown
cnt = Counter(r['status'] for r in rows)
src_of = lambda r: r.get('_tag') or ''
by_src = Counter()
for r in rows:
    f = r['results_files']
    by_src[(r.get('_tag') or ('pixel_gap / cost_feature / other'))] += 1
# group canonical by tab
def tab(r):
    f = r['feeds']
    return f.split(' / ')[0] + ' / ' + (f.split(' / ')[1].split(' (')[0].split(';')[0] if ' / ' in f else '')
L = []
L.append('# Registry of reported numbers\n')
L.append('One row per number the tracker (and so the paper draft) reports. Local only (gitignored). Built by `results/experiments/integrity_d0/scripts/build_registry.py` from the tracker CSVs and the D0 audit tables; no run, no evaluation, no number changed. `docs/REGISTRY.csv` is the full table.\n')
L.append('## Columns\n')
defs = {'row_id': 'R0001...', 'plain_name': 'plain-English description', 'claim': 'paper claim C1-C7, or "benchmark" for main-benchmark rows, or "unknown"', 'feeds': 'tracker tab / card or table the number appears in',
        'model': 'frozen backbone', 'nfe': 'number of network evaluations (steps)', 'method': 'method in words', 'cost': 'training cost in words', 'control_space': 'family of controls the sampler may learn',
        'endpoint': 'free (terminal level learned) or fixed (value)', 'cfg': 'guidance used', 'seeds': 'calibration seeds / runs', 'value': 'the reported number', 'sd': 'sample sd over seeds, when the tracker gives it',
        'metric': 'what the value measures', 'protocol': 'evaluation protocol', 'control_files': 'trained control files (relative to repo root)', 'results_files': 'score / result files', 'code_commit': '"pre-git": the repo first commit 38481da is a snapshot taken after these runs',
        'internal_names': 'internal run / key codes', 'status': 'canonical / superseded / diagnostic-only / invalid', 'superseded_by': 'row_id of the replacement', 'notes': 'caveats'}
for c in COLS:
    L.append(f'- `{c}`: {defs[c]}')
L.append('\n**Claim column.** No paper-claims list C1-C7 exists in docs/, consolidated/ or page/ (C5/C6/C7 in docs/cribs/HANDOFF.md are running-cost variants, a different thing). So main-benchmark and toy rows carry "benchmark" and every other row carries "unknown".\n')
L.append('## Counts\n')
L.append('By status: ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())) + f'; total {len(rows)}. Invalid: 0 (D0 marks none).\n')
tags = Counter(r['_tag'] for r in rows)
L.append('By source (rows): ' + '; '.join(f'{k} {v}' for k, v in tags.items()) + '.\n')
L.append('One row per (tracker row, metric): FID / FD rows, plus held-out cost, learned endpoint, learned terminal time and derived-difference columns where the tracker shows them. pixel_gap/results.csv (per-seed values) and overnight_checkpoints.csv are not given rows: their numbers are components of the summary rows. Skipped placeholders (not numbers): ' + ', '.join(f'{k} {v}' for k, v in placeholders.items()) + ' (main-benchmark rows with status other than done, including 16 "failed" rows whose invalid value is withheld in the tracker, plus one pixel_gap row still running).\n')
L.append('## Superseded -> canonical\n')
for r in rows:
    if r['status'] == 'superseded':
        t = [x for x in rows if x['row_id'] == r['superseded_by']][0]
        L.append(f'- {r["row_id"]} ({r["plain_name"]}) -> {t["row_id"]} ({t["plain_name"]})')
if mism:
    L.append('\nExpected re-quotes whose values differ (kept canonical, flagged in notes): ' + ', '.join(f'{a} vs {b}' for a, b in mism))
L.append('\n## Canonical rows by tracker tab\n')
g = defaultdict(list)
for r in rows:
    if r['status'] == 'canonical':
        g[tab(r)].append(r)
for k in sorted(g):
    L.append(f'\n### {k} ({len(g[k])} rows)\n')
    L.append('| row_id | plain_name | value |\n|---|---|---|')
    for r in g[k]:
        L.append(f'| {r["row_id"]} | {r["plain_name"].replace("|", "/")} | {r["value"]} |')
L.append('\n## Diagnostic-only rows\n')
dg = defaultdict(list)
for r in rows:
    if r['status'] == 'diagnostic-only':
        dg[tab(r)].append(r['row_id'])
for k, v in sorted(dg.items()):
    L.append(f'- {k}: {len(v)} rows ({v[0]} ... {v[-1]})')
L.append('\n## Unknown fields\n')
unk = Counter()
for r in rows:
    for c in COLS:
        if r[c] == U:
            unk[c] += 1
L.append('Cells with the literal value "unknown", per field: ' + (', '.join(f'{c} {n}' for c, n in sorted(unk.items())) or 'none') + '.\n')
for c in sorted(unk):
    ex_ = Counter(r['feeds'].split(' (')[0] for r in rows if r[c] == U)
    L.append(f'- `{c}` ({unk[c]} cells): ' + '; '.join(f'{k}: {v}' for k, v in ex_.most_common(6)))
L.append('- `claim`: "unknown" outside the main benchmark and toy tab because no C1-C7 claims list exists in docs/, consolidated/ or page/.')
L.append('- `nfe` of refree rows: each row ranks 7 samplers of mixed NFE; no single NFE.')
L.append('- `endpoint` of refree rows: not recorded in refree_pass.csv.')
L.append('- Not "unknown" but a stated non-value: baseline rows say "baseline\'s own schedule (not recorded in the tracker)" for `endpoint` (479 cells) and learned-baseline rows say "the baseline\'s own training loss (not recorded in the tracker)" for `cost`; learned-baseline `control_files` are "unknown (learned baseline; D0 did not trace baseline controls)" (D0 traced only "ours" rows).')
L.append('- GS and GAS abbreviations are not expanded anywhere in the repo files, so they are not expanded here.')
L.append('- `feeds` for cost-feature and pixel-gap rows names no card because docs/tracker HTML holds no such card.')
L.append('- Contamination flags in cost_feature_ablation (FD-DINOv2 contaminated for DINOv2-feature arms, FID contaminated for the Inception arm) are in the notes; those rows are not marked invalid because no file marks them so.')
open('docs/.REGISTRY.md.tmp', 'w').write('\n'.join(L) + '\n')
os.replace('docs/.REGISTRY.md.tmp', 'docs/REGISTRY.md')
print(len(rows), dict(cnt), 'mismatches', mism, 'placeholders', dict(placeholders))
