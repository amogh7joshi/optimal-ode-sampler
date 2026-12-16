"""Build docs/NAME_MAP.csv and results/ARCHIVE_README.md.

Documentation only: reads docs/REGISTRY.csv, docs/GLOSSARY.md, src/naming.py and the file names / JSON keys under results/;
writes the two outputs (temp name, then mv). Nothing under results/ is changed, moved or deleted.
No run values live in this script; counts, fields and statuses are read from the files at run time.
Run from the repo root:  python results/experiments/integrity_d0/scripts/build_name_map.py
Decoding rule: a stem is decoded token by token from the tables below (taken from docs/GLOSSARY.md and docs/naming.md);
a stem with any undecoded token gets "unknown (stem ...)" and status unknown (unless a registry row feeds the file).
Status: registry first (canonical > superseded > diagnostic when a file feeds several rows); then archive groups; else unknown.
"""
import csv, glob, json, os, re, sys
from collections import Counter, defaultdict

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'src'))
import naming  # noqa: E402  (classify_control / classify_label)

csv.field_size_limit(10 ** 9)
EXP = 'results/experiments/'
SKIP_DIRS = {'vendor', '__pycache__', 'scripts', 'repo', 'node_modules'}
EXTS = ('.json', '.jsonl', '.csv', '.tsv')

# ------------------------------------------------------------------ glossary terms
GLOSS = []
for _l in open('docs/GLOSSARY.md'):
    if _l.startswith('|') and not _l.startswith('|---') and not _l.startswith('| term'):
        GLOSS.append(_l.strip('|\n').split('|')[0].strip().replace('`', ''))
MISSING_TERMS = set()


def term(t):
    """glossary first-column text (backticks removed) equal to / containing t; else t is recorded as missing"""
    t0 = t.replace('`', '')
    for g in GLOSS:
        if g == t0:
            return g
    for g in GLOSS:
        if t0 in g:
            return g
    MISSING_TERMS.add(t0)
    return t0


# ------------------------------------------------------------------ registry
REG = list(csv.DictReader(open('docs/REGISTRY.csv')))
STATUS_MAP = {'canonical': 'canonical', 'superseded': 'superseded', 'diagnostic-only': 'diagnostic'}
FEED = defaultdict(list)  # path -> [(row_id, status)]


def reg_paths(cell):
    out = []
    for part in re.split(r';\s*', cell):
        part = part.strip()
        if not part.startswith('results/'):
            continue
        items = [x.strip() for x in part.split(', ')]
        first_exp = '/'.join(items[0].split('/')[:3]) + '/'
        for i, it in enumerate(items):
            if not it.startswith('results/'):
                it = first_exp + it  # second item of a ", " list is relative to the first item's experiment folder
            it = re.sub(r'\[.*\]$', '', it)
            out.extend(sorted(glob.glob(it)) if '*' in it else [it])
    return out


for _x in REG:
    for _c in ('control_files', 'results_files'):
        for _p in reg_paths(_x[_c]):
            FEED[_p].append((_x['row_id'], STATUS_MAP.get(_x['status'], 'unknown')))

# ------------------------------------------------------------------ file list
FILES = []
for dp, dn, fn in os.walk('results'):
    dn[:] = [d for d in dn if d not in SKIP_DIRS and not d.endswith('.dist-info')]
    for f in fn:
        if f.endswith(EXTS):
            FILES.append(os.path.join(dp, f))
FILES.sort()


def load(p):
    try:
        if p.endswith('.jsonl'):
            with open(p) as fh:
                return json.loads(fh.readline())
        if p.endswith('.json') and os.path.getsize(p) < 3e7:
            return json.load(open(p))
    except Exception:
        return None
    return None


# ------------------------------------------------------------------ token tables
MODELS = {
    'sit': ('SiT-XL/2 (ImageNet-256 latent flow)', 'SiT-XL/2 (sit, sit_cfg<g>)'),
    'edm2': ('EDM2-S (ImageNet-512 latent diffusion)', 'EDM2-S (edm2, edm2_img512)'),
    'fdcn': ('FlowDCN-XL (ImageNet-256 latent flow)', 'FlowDCN (flowdcn, fdcn)'),
    'flowdcn': ('FlowDCN-XL (ImageNet-256 latent flow)', 'FlowDCN (flowdcn, fdcn)'),
    'cifar10': ('EDM on CIFAR-10 (unconditional)', 'EDM (cifar10, ffhq, afhqv2; edm_cifar, edm_ffhq_afhq)'),
    'cifar': ('EDM on CIFAR-10 (unconditional)', 'EDM (cifar10, ffhq, afhqv2; edm_cifar, edm_ffhq_afhq)'),
    'ffhq': ('EDM on FFHQ-64 (unconditional)', 'EDM (cifar10, ffhq, afhqv2; edm_cifar, edm_ffhq_afhq)'),
    'afhqv2': ('EDM on AFHQv2-64 (unconditional)', 'EDM (cifar10, ffhq, afhqv2; edm_cifar, edm_ffhq_afhq)'),
    'afhq': ('EDM on AFHQv2-64 (unconditional)', 'EDM (cifar10, ffhq, afhqv2; edm_cifar, edm_ffhq_afhq)'),
}
FEATS = {'dino': 'DINOv2', 'inception': 'Inception', 'clip': 'CLIP ViT-L/14'}
TGTS = {'reference': 'teacher samples', 'data': 'real data images'}
TM_N, TM_SEED = 'N', '_s<seed>'
TM_MMD = 'MMD (mmd, cubic kernel)'
TM_MSE = 'paired latent MSE (mse, A4)'

LIT = {
    'ema': ('EMA iterate', ['EMA (ema, _ema)']), 'final': ('last training iterate', ['final / _final']),
    '50k': ('scored on 50,000 images', ['_50k']), 'val10k': ('scored on 10,000 validation-noise images', ['_val10k']),
    'dino': ('FD-DINOv2 row', ['_50k_dino / _dino']),
    'mmd': ('cubic MMD cost', [TM_MMD]), 'mse': ('paired latent MSE cost', [TM_MSE]),
    'energy': ('energy-distance cost', ['energy distance (energy, A2 of cost study)']),
    'mmdlast': ('MMD cost, last iterate reported', ['mmdlast']),
    'msemmd': ('MSE plus lambda x MMD cost', ['mse_mmd']), 'mse_mmd': ('MSE plus lambda x MMD cost', ['mse_mmd']),
    'l1': ('paired latent L1 cost', ['l1']), 'free': ('free endpoint', ['_fixed / _free', 'free endpoint']),
    'fixed': ('fixed endpoint', ['_fixed / _free', 'fixed endpoint']),
    'freeend': ('free learned endpoint (V1)', ['freeend (V1)', 'free endpoint']),
    'S1': ('S1 restricted-history space', ['S1 (S1_restricted_history)']), 'S2': ('S2 full-history space', ['S2 (S2_full_history)']),
    'S3': ('S3 unrestricted-weights space', ['S3 (S3_unrestricted_weights)']), 'S4': ('S4 unrestricted-causal space', ['S4 (S4_unrestricted_causal)']),
    'finA': ('FINAL A (CLS-token MMD cost)', ['FINAL A / finA']), 'finB': ('FINAL B (CLS + mean-patch MMD cost)', ['FINAL B / finB']),
    'finAs': ("FINAL A' (A with learned start level)", ["FINAL A' / finAs"]),
    'A': ('candidate A (CLS-token MMD cost)', ['A / B (candidate letters)']), 'B': ('candidate B (CLS + mean-patch MMD cost)', ['A / B (candidate letters)']),
    'ours': ('our learned sampler', ['"ours"']),
    'ours3': ('ours3 history family (3 most recent outputs)', ['ours3 / restricted / band']),
    'ours2': ('ours2 velocity band of width 2', ['ours2']), 'tonly': ('learn only step times', ['tonly / wonly']),
    'wonly': ('learn only weights', ['tonly / wonly']), 'dist': ('variant tag "dist" (meaning unknown in glossary)', ['dist']),
    'fid': ('variant tag "fid" (design tuned on a FID-style score)', ['fid (suffix in ours3_N15_fid)']),
    'dssrel': ('our design initialised from the released DSS coefficients', ['dssrel']),
    'dssgrid': ('DSS time grid only, other controls ours or classical', ['dssgrid, bezgrid']),
    'bezgrid': ('BezierFlow time grid only, other controls ours or classical', ['dssgrid, bezgrid']),
    'mmdxi': ('MMD cost with free evaluation offsets xi', ['xi (mmdxi, v3xi, f1_*, fdcn_mmdxi)']),
    'v3xi': ('V3: free evaluation offsets xi', ['xi (mmdxi, v3xi, f1_*, fdcn_mmdxi)']),
    'v4a': ('V4a: CLS + patch MMD', ['V1 ... V8']), 'v5fd': ('V5: Frechet-distance cost', ['fd (V5, v5fd)']),
    'v6rbf': ('V6: RBF-kernel MMD', ['mmd_rbf / RBF-MMD (T3, V6)']), 'v7cls': ('V7: class-aware MMD', ['V1 ... V8']),
    'rbf': ('RBF-kernel MMD cost', ['mmd_rbf / RBF-MMD (T3, V6)']),
    'kf3': ('kernel-fix 3 control', ['v6rbf, v7cls, v4a, v5fd, v3xi, kf3, msek, sd2']),
    'msek': ('msek control (meaning unknown in glossary)', ['msek']),
    'c5cfg': ('per-step learned guidance weight', ['c5cfg']), 'c3rbfbank': ('RBF cost with a FIFO bank of 20 minibatches', ['c3rbfbank']),
    'mb64cos': ('minibatch 64, cosine learning-rate schedule', ['mb<n> (mb8, mb64cos, mb128)']),
    'as_full': ('our full-history EDM2 family (S2 + fixed endpoint)', ['as_full, as_r3']),
    'as_r3': ('as_r3 control (3-output-history EDM2 family)', ['as_full, as_r3']),
    'pu_dino': ('paired DINO cost (pu_)', ['paired vs unpaired (pu_)']), 'pu_l1': ('paired L1 cost (pu_)', ['paired vs unpaired (pu_)']),
    'ddim': ('DDIM start grid', ['ddim, ddimlsnr, dpm2m, dpm3m (init)']), 'ddimlsnr': ('DDIM log-SNR-uniform start grid', ['ddim, ddimlsnr, dpm2m, dpm3m (init)']),
    'dpm2m': ('DPM-Solver++ 2M start', ['ddim, ddimlsnr, dpm2m, dpm3m (init)']),
    'nocfg': ('no classifier-free guidance', ['nocfg']), 'g1375c4': ('CFG 1.375 on 4 latent channels', ['g1375c4']),
    'g15c3': ('guidance variant with 3 channels', ['g15c3']), 'sd2': ('variant tag "sd2" (meaning unknown in glossary)', ['sd2']),
    'sd3': ('variant tag "sd3" (meaning unknown in glossary)', ['sd3']), 'conv': ('at the conventional endpoint', ['conv']),
    'st600': ('step-matched retrain (600 optimizer steps)', ['st600']), 'reused': ('row reused from an earlier identical-protocol run', ['reused']),
    'afs': ('with analytical first step', ['AFS (analytical first step)']),
    'oldvgg': ('old VGG16-feature pipeline', ['vgg16 / oldvgg']), 'vgg': ('VGG16-feature cost', ['vgg16 / oldvgg']),
    'sgd': ('SGD optimiser', ['sgd, adam64, lbfgs, Lion']), 'lbfgs': ('L-BFGS optimiser', ['sgd, adam64, lbfgs, Lion']),
    'hc': ('hc coordinates (step size + coefficients)', ['hc / w / data']), 'w': ('w coordinates (raw weight matrix)', ['hc / w / data']),
    'data': ('data coordinates (our noise-level form)', ['hc / w / data']),
    'epi': ('endpoint edit i: only a_N overwritten', ['epi']), 'epii': ('endpoint edit ii: a_N overwritten, last row rescaled', ['epii']),
    'tv': ('terminal-variant control', ['tv_T<n>']),
    'rc': ('running-cost arm', ['C5 / C6 / C7 (running costs, rc_*)']), 'sweep': ('weight sweep', ['lam (lambda, running-cost weight']),
    'C5': ('running cost C5 (state-distribution match)', ['C5 / C6 / C7 (running costs, rc_*)']),
    'C6': ('running cost C6 (model-output match)', ['C5 / C6 / C7 (running costs, rc_*)']),
    'C7': ('running cost C7 (local error vs a fine solve)', ['C5 / C6 / C7 (running costs, rc_*)']),
    'pdino': ('paired DINOv2 distance', ['paired DINOv2 (feat_paired, A3)']),
    'mmdvgg': ('MMD cost on VGG16 features', ['vgg16 / oldvgg']),
    'sit': ('SiT-XL/2', [MODELS['sit'][1]]), 'edm2': ('EDM2-S', [MODELS['edm2'][1]]), 'fdcn': ('FlowDCN', [MODELS['fdcn'][1]]),
    'full': ('full-history family', ['dss (family label inside our controls)']),
    'init': ('initial sampler before training', ['warm start / init']),
    'bez': ('BezierFlow baseline', ['BezierFlow (bez, bezierflow)']), 'dss': ('DSS design', ['dss (family label inside our controls)']),
    'euler': ('Euler solver', ['Euler']), 'heun': ('Heun solver', ['Heun']), 'ipndm': ('iPNDM solver', ['iPNDM (ipndm)']),
    'dpmpp2m': ('DPM-Solver++ 2M', ['DPM-Solver++ 2M / 3M (dpmpp2m, dpmpp3m)']), 'dpmpp3m': ('DPM-Solver++ 3M', ['DPM-Solver++ 2M / 3M (dpmpp2m, dpmpp3m)']),
    'unipc3': ('UniPC order 3', ['UniPC (unipc3)']), 'ab2': ('Adams-Bashforth order 2', ['AB1-AB4 (ab1..ab4)']), 'ab3': ('Adams-Bashforth order 3', ['AB1-AB4 (ab1..ab4)']),
    'optimal': ('optimal-control sampler of the early SiT study', ['optimal_v1']),
    'feat_paired': ('paired DINOv2 distance cost', ['paired DINOv2 (feat_paired, A3)']),
    'vgg16': ('VGG16-feature cost', ['vgg16 / oldvgg']), 'lpips': ('paired LPIPS cost', ['lpips']),
    'lpipsmmd': ('LPIPS plus DINOv2 MMD cost', ['lpips_mmd / lpipsmmd']), 'sslr18': ('SimCLR ResNet-18 feature cost', ['sslr18']),
    'firststep': ('analytical-first-step sensitivity (D0 = lam D_net + (1-lam) D_afs)', ['firststep']),
    'info': ('read-off information record', ['readoff']),
    'ref': ('pixel-gap reference row', ['ref_GAS, ref_GS, ref_GS_port, ref_ours_FINAL']),
    'gas': ('GAS baseline', ['GAS']), 'gs': ('GS baseline', ['GS']), 'ld3': ('LD3 baseline', ['LD3']), 'amed': ('AMED baseline', ['AMED (amed_solver, amed_plugin)']),
    'f1': ('F1: time shift (xi)', ['F1 / F2 / F3 / F4 (CIFAR)']), 'f2': ('F2: full history', ['F1 / F2 / F3 / F4 (CIFAR)']),
    'f3': ('F3: DPM++3M start', ['F1 / F2 / F3 / F4 (CIFAR)']), 'f4': ('F4: all three of F1-F3', ['F1 / F2 / F3 / F4 (CIFAR)']),
    'adam64': ('Adam optimiser', ['sgd, adam64, lbfgs, Lion']), 'check': ('check variant', ['check, gate, gate.json']),
    'fp32': ('float32 evaluation', []),
    'obj_adv': ('SiT objective variant adv (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_mmdR': ('SiT objective variant mmdR (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_mmdT': ('SiT objective variant mmdT (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_mse': ('SiT objective variant mse', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_mseadv': ('SiT objective variant mseadv (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_msemmdR': ('SiT objective variant msemmdR (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_traj': ('SiT objective variant trajectory matching', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'obj_trajmmdT': ('SiT objective variant trajmmdT (definition not documented)', ['trajmmdT, mmdT, mmdR, mseadv, adv, msemmdR']),
    'cs': ('comparison-space arm (cost on another feature space)', ['comparison space (cs_<space>_<p/u>)']),
    'dinol': ('larger DINO features', ['comparison space (cs_<space>_<p/u>)']), 'dinos': ('smaller DINO features', ['comparison space (cs_<space>_<p/u>)']),
    'incep': ('Inception features', ['comparison space (cs_<space>_<p/u>)']), 'latent': ('latent space', ['comparison space (cs_<space>_<p/u>)']),
    'pixel': ('pixel space', ['comparison space (cs_<space>_<p/u>)']), 'rand': ('random-network features', ['comparison space (cs_<space>_<p/u>)']),
}
RX = [
    (r'N(\d+)', lambda m: (f'{m.group(1)} steps', [TM_N])),
    (r's(12\d)', lambda m: (f'training seed {m.group(1)}', [TM_SEED])),
    (r'it(\d+)', lambda m: (f'iterate tag it{m.group(1)}', ['it<n> (_it30)'])),
    (r'val(\d+)k', lambda m: (f'scored on {m.group(1)},000 validation-noise images', ['_val10k'])),
    (r'(\d+)k', lambda m: (f'scored on {m.group(1)},000 images', ['_50k'])),
    (r'at(\d+\.\d+)', lambda m: (f'trained at another guidance, evaluated at CFG {m.group(1)}', ['_at<g> (_at1.375)'])),
    (r'g(\d+\.\d+)', lambda m: (f'CFG {m.group(1)}', ['g<cfg> (g1.375, g3.0)'])),
    (r'lr(\d+(?:\.\d+)?)', lambda m: (f'learning-rate multiplier {m.group(1)}', ['lr0.5 / lr1 / lr2'])),
    (r'lam(\d+(?:\.\d+)?)', lambda m: (f'running-cost weight lambda {m.group(1)}', ['lam (lambda, running-cost weight'])),
    (r'l(\d+(?:\.\d+)?)', lambda m: (f'running-cost weight lambda {m.group(1)}', ['lam (lambda, running-cost weight'])),
    (r'mb(\d+)', lambda m: (f'minibatch {m.group(1)}', ['mb<n> (mb8, mb64cos, mb128)'])),
    (r'r([123])', lambda m: (f'r{m.group(1)} (run / round index or running cost R{m.group(1)})', ['r1, r2, r3 (CIFAR suffix)'])),
    (r'end(\d+)', lambda m: (f'endpoint tag end{m.group(1)} (fixed at 0.{m.group(1)[1:]} per docs/naming.md)', ['fixed endpoint'])),
    (r'T([1-4])', lambda m: (f'terminal variant T{m.group(1)}', ['tv_T<n>'])),
    (r'a0p(\d+)', lambda m: (f'endpoint a_N fixed at 0.{m.group(1)}', ['sigN_a0p*', 'a_N suffixes a0p01'])),
    (r'step(\d+)', lambda m: (f'checkpoint at optimizer step {m.group(1)}', ['it<n> (_it30)'])),
    (r'bank(\d+)k', lambda m: (f'teacher-feature bank of {m.group(1)},000', ['bank / bank10k'])),
    (r'part(\d+)of(\d+)', lambda m: (f'piece {m.group(1)} of {m.group(2)} of a split scoring job', ['shard<k>, parts'])),
    (r'sd(\d)', lambda m: (f'variant tag sd{m.group(1)} (meaning unknown in glossary)', ['sd2'])),
    (r'lr(\d+)', lambda m: (f'learning-rate multiplier {m.group(1)}', ['lr0.5 / lr1 / lr2'])),
]
RXC = [(re.compile(p), f) for p, f in RX]


def decode_tokens(tokens, extra=None):
    """-> (phrases, terms) or None when any token is undecoded"""
    extra = extra or {}
    ph, tm = [], []
    i = 0
    while i < len(tokens):
        hit = None
        for k in (3, 2, 1):
            if i + k <= len(tokens):
                key = '_'.join(tokens[i:i + k])
                hit = extra.get(key) or LIT.get(key)
                if hit:
                    i += k
                    break
        if hit:
            ph.append(hit[0]); tm += hit[1]
            continue
        t = tokens[i]
        for rx, fn in RXC:
            m = rx.fullmatch(t)
            if m:
                p, ts = fn(m); ph.append(p); tm += ts; hit = True
                break
        if not hit:
            return None
        i += 1
    return ph, tm


def strip_ext(f):
    for s in ('.meta.json', '.ctl.json', '.json', '.jsonl', '.csv', '.tsv'):
        if f.endswith(s):
            return f[:-len(s)], s
    return f, ''


def model_ctx(e, stem, d):
    """-> (model phrase, glossary term, remaining tokens)"""
    parts = e.split('/')
    top = parts[0]
    toks = stem.split('_')
    if top.startswith('toy2d'):
        m = re.search(r'toy_([a-z_]+?)_(flow|diffusion)', e)
        if m:
            return f"2-D toy {m.group(1).replace('_', ' ')} ({m.group(2)} teacher)", '`toy_<ds>_flow` / `toy_<ds>_diffusion`', toks
        m = re.match(r'toy2d/([a-z_]+)/', e)
        if m and m.group(1) in ('moons', 'checkerboard', 'eight_gaussians', 'two_spirals'):
            return f"2-D toy {m.group(1).replace('_', ' ')} (frozen original toy)", 'toy2d, toy2d_src, toy2d_generic', toks
        return '2-D toys', 'toy2d, toy2d_src, toy2d_generic', toks
    fixed = {'edm_cifar': ('EDM on CIFAR-10 (unconditional)', MODELS['cifar10'][1]), 'sit_xl2': ('SiT-XL/2 (ImageNet-256 latent flow)', MODELS['sit'][1]),
             'flowdcn': (MODELS['fdcn'][0], MODELS['fdcn'][1]), 'dit_xl2': ('DiT-XL/2 (ImageNet-256)', 'DiT-XL/2 (dit_xl2)'),
             'sd15_coco': ('Stable Diffusion 1.5 on COCO', 'SD1.5 / COCO (sd15_coco)'), 'cifar10': (MODELS['cifar10'][0], MODELS['cifar10'][1]),
             'optimal_v1': ('SiT-XL/2 early optimal-control study (optimal_v1)', MODELS['sit'][1])}
    if top == 'edm2_img512':
        return ('EDM2-S (ImageNet-512 latent diffusion), unguided' if 'noguid' in parts else 'EDM2-S (ImageNet-512 latent diffusion), guidance 1.4'), MODELS['edm2'][1], toks
    if top == 'edm_ffhq_afhq':
        ds = 'FFHQ-64' if 'ffhq' in parts[1:] else 'AFHQv2-64' if 'afhqv2' in parts[1:] else 'FFHQ-64 / AFHQv2-64'
        return f'EDM on {ds} (unconditional)', MODELS['ffhq'][1], toks
    if top in fixed:
        return fixed[top][0], fixed[top][1], toks
    if top == 'final_ours':
        sub = parts[1]
        km = {'sit': 'sit', 'flowdcn': 'fdcn', 'edm2': 'edm2', 'cifar': 'cifar10', 'ffhq': 'ffhq', 'afhq': 'afhqv2'}
        if sub in km:
            return MODELS[km[sub]][0], MODELS[km[sub]][1], toks
        if sub == 'analysis':
            for p in parts[2:]:
                if p in ('sit', 'edm2'):
                    return MODELS[p][0], MODELS[p][1], toks
            if any(p in ('sit_from_fdcn', 'fdcn_from_sit') for p in parts):
                return 'SiT-XL/2 and FlowDCN-XL (cross-model transfer)', MODELS['fdcn'][1], toks
            if toks and toks[0] in ('sit', 'edm2'):
                return MODELS[toks[0]][0], MODELS[toks[0]][1], toks[1:]
            return 'final_ours analysis (model not stated in the path)', 'final_ours', toks
        if sub == 'vggfeat':
            return 'EDM pixel models (CIFAR-10 / FFHQ / AFHQv2)', 'vgg16 / oldvgg', toks
        return 'final_ours (model not stated)', 'final_ours', toks
    if top == 'parameterization':
        return MODELS['sit'][0], MODELS['sit'][1], toks
    if len(toks) > 1 and toks[0] in ('euler', 'ref') and toks[1] in MODELS:
        return MODELS[toks[1]][0], MODELS[toks[1]][1], [toks[0]] + toks[2:]
    if toks and toks[0] == 'reused' and len(toks) > 1 and toks[1] in MODELS:
        return MODELS[toks[1]][0], MODELS[toks[1]][1], ['reused'] + toks[2:]
    if toks and toks[0] in MODELS:
        return MODELS[toks[0]][0], MODELS[toks[0]][1], toks[1:]
    if isinstance(d, dict) and isinstance(d.get('model'), str) and d['model'] in MODELS:
        return MODELS[d['model']][0], MODELS[d['model']][1], toks
    return None, None, toks


def control_space_text(rec):
    cfg = rec.get('config')
    if cfg is None:
        return None, []
    sp, cons = rec.get('space'), rec.get('constraints') or []
    ph, tm = [], []
    if sp == naming.S1:
        ph.append('S1 restricted-history space'); tm.append('S1 (S1_restricted_history)')
    elif sp == naming.S2:
        ph.append('S2 full-history space'); tm.append('S2 (S2_full_history)')
    else:
        ph.append(f"not an S1-S4 space ({rec.get('note', cfg)})"); tm.append('D_*, T_*, V_*, P_*, B_*, O_* config ids')
    if cfg[0] in 'DTVP' or cfg == 'B_toy_tableau_readoff':
        ph.append('fixed endpoint' if 'fixed_endpoint' in cons else 'free endpoint')
        tm.append('fixed endpoint' if 'fixed_endpoint' in cons else 'free endpoint')
    return ', '.join(ph), tm


KIND_WHAT = {
    'control': 'The file stores the learned sampler coefficients (a control), not a score.',
    'score': 'The file stores sample-quality scores of that sampler (FID / FD-DINOv2, or W2 for the 2-D toys).',
    'analysis': 'The file stores a held-out cost, sensitivity or diagnostic computed from that sampler.',
    'results table': 'The file is a table of result rows.',
    'other': 'The file is bookkeeping or a check (gate, job list, manifest, meta, selection or similar).',
}


def kind_of(e):
    parts = e.split('/')
    f = parts[-1]
    pset = parts[:-1]
    if 'controls' in pset or f.endswith('.ctl.json') or (parts[0] == 'endpoint' and 'edited' in pset) \
            or (parts[0] in ('toy2d_src', 'toy2d_generic') and re.fullmatch(r'N\d+_s\d+\.json', f)) \
            or e.startswith('core_checks/train_sit') or (parts[0] == 'edm2_img512' and 'learned' in pset and not f.endswith('.meta.json')) \
            or (parts[0] == 'edm2_img512' and 'gas' in pset) \
            or (parts[0] == 'parameterization' and len(parts) == 2 and re.match(r'(hc|w|data)_', f)):
        return 'control'
    if 'scores' in pset or f.startswith(('scores_adm', 'results_50k', 'results_val')) or f == 'scores.json' or re.fullmatch(r'results_\d+k(_dino)?\.json', f) \
            or e.startswith(('sit_xl2/fid/', 'sit_xl2/sota/results/', 'sit_xl2/rk2/results', 'sit_xl2/three_weight/results',
                             'sit_xl2/distribution/results', 'pixel_gap/readoff/')) \
            or (parts[0] in ('toy2d_src', 'toy2d_generic') and not f.endswith('.ctl.json') and not re.fullmatch(r'N\d+_s\d+\.json', f)
                and f.endswith('.json') and 'work' not in ''.join(pset)):
        return 'score'
    if any(p in ('analysis', 'heldout', 'mmd', 'sens', 'sens_batch', 'pmp', 'diag', 'checks', 'check', 'parts', 'multipliers', 'active_set', 'verify',
                 'matched_mse') for p in pset) or f.startswith(('heldout', 'output_check', 'gradcheck', 'check', 'part3', 'part1')) \
            or f in ('shadow_price.json', 'precheck.json', 'spectra.json', 'latent_stats.json'):
        return 'analysis'
    if f.endswith(('.csv', '.tsv')) or f.startswith(('results', 'summary', 'collected', 'tracker', 'rows', 'selection', 'expB')) \
            or re.match(r'(scaled_)?targets', f):
        return 'results table'
    return 'other'

EP_ARMS = {'A1': ('free endpoint (arm A1)', ['A1 / A2 (endpoint study)', 'free endpoint']),
           'A2': ('endpoint fixed at the conventional value (arm A2)', ['A1 / A2 (endpoint study)', 'fixed endpoint'])}
CF_ARMS = {k: (v, ['A1 / A2 / A3 / A4 (cost/feature study, Part A)']) for k, v in
           {'A1': 'cubic MMD cost (arm A1)', 'A2': 'energy-distance cost (arm A2)', 'A3': 'paired DINOv2 distance cost (arm A3)',
            'A4': 'paired latent MSE cost (arm A4)'}.items()}
PG = {'A1': ('A1: free s from base', ['A1-A4 (pixel-gap overnight)']), 'A2': ('A2: A1 + free rows', ['A1-A4 (pixel-gap overnight)']),
      'A3': ('A3: A2 + AFS', ['A1-A4 (pixel-gap overnight)']), 'A4': ('A4: same family started from DPM-Solver++3M', ['A1-A4 (pixel-gap overnight)']),
      'B1': ('B1: bank of 10k', ['B1-B4 (pixel gap)']), 'B2': ('B2: energy distance', ['B1-B4 (pixel gap)']),
      'B3': ('B3: DINO + SimCLR features', ['B1-B4 (pixel gap)']), 'B4': ('B4: bank10k + energy + dino_ssl features', ['B4 (pixel gap)']),
      'D1': ('D1', ['D1']), 'D2': ('D2: relaxed family started from the GAS read-off', ['D2 / D2r']),
      'D2r': ('D2r: D2 rerun with B4 settings', ['D2 / D2r']), 'D3': ('D3: relaxed family started from our own S2 optimum', ['D3']),
      'b32x10': ('10x training steps (batch 32)', ['Step 2']), 'b256': ('batch 256', ['Step 2']), 'b256x10': ('batch 256, 10x steps', ['Step 2']),
      'afs': ('with analytical first step', ['AFS (analytical first step)']), 'B4cfg': ('B4 configuration', ['B4 (pixel gap)']),
      'energy': ('energy-distance cost', ['energy distance (energy, A2 of cost study)']), 'dinossl': ('DINOv2 + SimCLR-ResNet18 features', ['dino_ssl / dinossl (B3)']),
      'bank10k': ('teacher-feature bank of 10,000', ['bank / bank10k']), 'base': ('base sampler (DPM-Solver++-style start)', ['relaxed']),
      'relaxed': ('relaxed family (S2 + free s + free rows + AFS)', ['relaxed']), 'gasinit': ('started from the GAS read-off', ['D2 / D2r']),
      'oursinit': ('started from our own S2 optimum', ['D3']), 'gs': ('GS read-off', ['readoff']), 'gas': ('GAS read-off', ['readoff']),
      's_eq_a': ('read-off with s := a', ['s_eq_a']), 'readoff': ('read-off of the released solver', ['readoff']), 'rowsum': ('read-off with weights rescaled to our row-sum rule', ['rowsum']),
      'eq': ('', []), 's': ('free evaluation levels s', ['free evaluation levels (s ≠ a)']), 'afs': ('with analytical first step', ['AFS (analytical first step)']), 'cfg': ('', []), 'dpm3m': ('DPM-Solver++ 3M', ['DPM-Solver++ 2M / 3M (dpmpp2m, dpmpp3m)']),
      'rows': ('free rows', ['relaxed']), 'checkpoints': ('', []), 'oldinit': ('old initialisation', ['Bb']), 'step': ('', [])}
CTX = [(r'^endpoint/', EP_ARMS), (r'^cost_feature_ablation/', CF_ARMS), (r'^pixel_gap/', PG)]

SUB_WHAT = [
    (r'^endpoint/(mmd|sens)/', 'Held-out cost J of the sampler and its derivatives with respect to the endpoint (analysis).'),
    (r'^endpoint/sens_batch/', 'Same endpoint derivatives of the held-out cost, on a fixed batch (analysis).'),
    (r'^cfg_ablation/analysis/', 'Held-out cost of the control at a guidance, with finite-difference checks and the control written in both forms (analysis).'),
    (r'^cost_feature_ablation/heldout/', 'Held-out values of every candidate cost (MSE, paired DINO, MMD, energy; three feature networks) for that control (analysis).'),
    (r'^edm2_img512/pmp/', 'Probe of the control: its cost J against the teacher, convergence check and predictions P1/P2 (analysis).'),
    (r'^edm2_img512/structure/multipliers/', 'Shadow prices (Lagrange multipliers) of the constraints at the trained control (analysis).'),
    (r'^final_ours/analysis/E1b/.*summary', 'Gradient-cancellation summary (E1b) on test noises for the raw and EMA iterates (analysis).'),
]


def sub_what(e, kind):
    for rx, ph in SUB_WHAT:
        if re.match(rx, e):
            return ph
    return KIND_WHAT[kind]


FIXED = [  # (regex on path after results/experiments/, phrase, terms, with_model)
    (r'^cfg_ablation/collected\.json$', 'collected scores of all CFG-ablation controls at all evaluation guidances', [], False),
    (r'^cfg_ablation/jobs\.json$', 'list of jobs submitted for the CFG-ablation study', ['part A / B / C / D (CFG study)'], False),
    (r'^cfg_ablation/feature_check\.json$', 'check of the feature extractor used by the CFG-ablation cost', ['check, gate, gate.json'], False),
    (r'^cfg_ablation/regression_g(\d+\.\d+)\.json$', 'regression check of the CFG-ablation code against earlier results at one guidance', ['g<cfg> (g1.375, g3.0)', 'check, gate, gate.json'], False),
    (r'^cfg_ablation/checks/', 'pre-flight / consistency check output of the CFG-ablation code, not a result', ['check, gate, gate.json'], False),
    (r'^cost_feature_ablation/(results\.csv|tracker_summary\.csv|summary\.json)$', 'summary table of the cost / feature-space study (rows per cost, features, target, steps)', ['Part A / Part B (cost/feature)'], False),
    (r'^cost_feature_ablation/teacher_time\.json$', 'time taken to produce the teacher samples used by the cost / feature-space study', ['teacher'], False),
    (r'^endpoint/(rows\.csv|rows\.json)$', 'summary rows of the endpoint study (learned endpoint, FID, sensitivity per model and steps)', ['A1 / A2 (endpoint study)'], False),
    (r'^endpoint/(expB\.csv|expB_summary\.json)$', 'summary of experiment B of the endpoint study (endpoint sweep with an accurate untrained solver)', ['Exp A / Exp B (endpoint study)'], False),
    (r'^endpoint/jobs(_n\d+|_expB)?\.json$', 'list of jobs submitted for the endpoint study', ['Exp A / Exp B (endpoint study)'], False),
    (r'^endpoint/expB/(sit|edm2)_opt\.json$', 'experiment B: conventional versus FID-optimal endpoint for one model', ['Exp A / Exp B (endpoint study)'], False),
    (r'^endpoint/expB/(sit|edm2)_(50k|val10k)(_mmd_mixed)?/results\.json$', 'experiment B: endpoint sweep with an accurate untrained solver, scored on images', ['Exp A / Exp B (endpoint study)'], False),
    (r'^endpoint/checks/', 'pre-flight / consistency check output of the endpoint study, not a result', ['check, gate, gate.json'], False),
    (r'^pixel_gap/(tracker_summary|tracker_sensitivity|results)\.csv$', 'summary table of the pixel-model gap study (FID per arm, gap to GAS, share of the gap closed)', ['gap to GAS, share closed'], False),
    (r'^pixel_gap/overnight/overnight(_checkpoints|_d\d+)?\.csv$', 'table of the overnight pixel-gap runs (config, step, validation cost, FID-10k)', ['A1-A4 (pixel-gap overnight)'], False),
    (r'^pixel_gap/replicate/.*\.csv$', 'table of the pixel-gap replication runs (B4 / A4 reruns, objective resolution)', ['`P_B4_*`'], False),
    (r'^pixel_gap/replicate/scores/objres_', 'scores of the objective-resolution check of the pixel-gap replication', ['`P_B4_*`'], False),
    (r'^refree_cost/(sit|edm2)/meta\.json$', 'settings of the reference-free cost check (draws, noise levels, resamples, features)', ['`spearman`, `floor_ratio`, kernels `dino_cubic` / `dino_gaus'], True),
    (r'^refree_cost/(sit|edm2)/rows\.csv$', 'rows of the reference-free cost check (rank correlation of the cost with FID per noise level)', ['`spearman`, `floor_ratio`, kernels `dino_cubic` / `dino_gaus'], True),
    (r'^control_spaces/equivalence_', 'check that the control spaces S1-S4 reproduce the same samples as the old code (equivalence test)', ['`embed()`', 'S1 (S1_restricted_history)'], False),
    (r'^core_checks/smoke_train\.json$', 'smoke training run of our sampler (short test run)', ['`smoke`'], False),
    (r'^core_checks/.*_ours\.json$', 'core reproduction scores of our sampler for one model', ['check, gate, gate.json'], False),
    (r'^core_checks/(sit_ab3|sit_unipc3|edm2_ipndm|sit_retrained|smoke_score|ffhq_ours_scripts)\.json$', 'core reproduction score of one solver', ['check, gate, gate.json'], False),
    (r'^integrity_d0/output_check_', 'D0 integrity check: sample outputs from the stored control compared with a re-run (rms differences)', ['D0'], False),
    (r'^integrity_d0/part\d+_', 'table of the D0 integrity audit (consistency of stored controls and scores)', ['D0'], False),
    (r'^second_order/(scaled_)?targets\.tsv$', 'list of controls (and their paths) used as targets of the second-order study', ['E1-E11 (final_ours/analysis)'], False),
    (r'^second_order/out/', 'second-order (Hessian) analysis output for one control', [], False),
    (r'^schedule_v[12]/', 'Euler error-profile / equidistributed-grid study output', [], False),
    (r'^free_euler/', 'free-Euler study: Euler with independent step lengths and evaluation times, learned on one model', [], False),
    (r'^optimal_v1/', 'early optimal-control study output (SiT)', [], False),
    (r'^formulations/', 'formulation check output (scores of the same sampler written in different forms)', ['velocity_form'], False),
    (r'^rescored/scores\.json$', 'rescored FID of the training-free baselines (DiT-XL/2 and others) with a common protocol', ['ADM protocol'], False),
    (r'^(dit_xl2|flowdcn)/scores_adm\.json$', 'FID (ADM protocol) of training-free solvers on this model, one entry per solver / steps / guidance', ['ADM protocol'], True),
    (r'^sd15_coco/results\.jsonl$', 'results of the Stable Diffusion 1.5 / COCO runs (no results kept)', ['SD1.5 / COCO (sd15_coco)'], False),
    (r'^cifar10/summary\.json$', 'summary of the CIFAR-10 reference runs', [], False),
    (r'^(edm2_img512|edm_cifar|edm_ffhq_afhq)/results(_pop\d+)?\.jsonl$', 'results rows (FID per method and steps) of this EDM-family model', [], True),
    (r'^edm_cifar/(ld3_fix/results|logs/b\d_smoke_results)\.jsonl$', 'results rows (FID per method and steps) of the LD3 fix / smoke run on CIFAR-10', ['LD3'], True),
    (r'^edm_cifar/readout/summary\.json$', 'readout table of all CIFAR-10 designs (method, steps, FID, init, GPU minutes, parameters)', [], True),
    (r'^final_ours/[a-z0-9]+/results\.jsonl$', 'results rows (FID, FD-DINOv2 per method and steps) of the final method on this model', ['final_ours'], True),
    (r'^final_ours/[a-z0-9]+/results_50k(_dino)?\.json$', 'FID-50k (or FD-DINOv2) of each final control, keyed by control stem', ['FID-50k', 'final_ours'], True),
    (r'^final_ours/[a-z0-9]+/heldout_J\w*\.json$', 'held-out training cost J of each final control (1000 test noises, float64)', ['held-out J', 'final_ours'], True),
    (r'^final_ours/[a-z0-9]+/gate(_freestart)?\.json$', 'pre-run check that the port reproduces the reference sampler', ['`gate`'], True),
    (r'^final_ours/[a-z0-9]+/selection(_freestart|_resumed)?\.json$', 'selection of candidate (A or B) and iterate per run by FID-10k on validation noise', ['A / B (candidate letters)', 'FID-10k val'], True),
    (r'^final_ours/[a-z0-9]+/jobs[\w]*\.json$', 'list of jobs submitted for the final runs', ['final_ours'], True),
    (r'^final_ours/[a-z0-9]+/bank_patch_part\d\.json$', 'check of the CLS + patch feature bank pieces against the headline bank', ['bank / bank10k', 'check, gate, gate.json'], True),
    (r'^final_ours/analysis/(E\d+b?|E\d+_guidance)/(?:[\w/]+/)?(results|sit|edm2|jobs\w*|seed\d+|heldout_J\w*|\w*init_check|mmdfix_nu|results_\d+k(_dino)?|results\d+k)\.jsonl?$',
     'ANALYSIS', ['E1-E11 (final_ours/analysis)'], True),
    (r'^final_ours/poster', 'manifest or check of the sample picks used for a poster figure', ['final_ours'], False),
    (r'^final_ours/vggfeat/gradcheck_', 'gradient check of the VGG16-feature cost on one dataset', ['vgg16 / oldvgg'], False),
    (r'^final_ours/vggfeat/results\.jsonl$', 'results rows of the VGG16-feature runs', ['vgg16 / oldvgg'], False),
    (r'^final_ours/(edm2|sit)/termcost/(check|latent_stats|spectra|heldout_J|jobs)\.json$', 'terminal-cost study diagnostic (latent statistics / spectra / check)', ['`tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdf'], True),
    (r'^final_ours/edm2/termcost/results\.jsonl$', 'results rows of the terminal-cost study (MMD or MSE cost, fixed or free endpoint)', ['`tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdf'], True),
    (r'^final_ours/sit/termcost/(results\.json|heldout_J\w*\.json|results_\d+k_dino\.json)$', 'terminal-cost study table (MMD or MSE cost, fixed or free endpoint)', ['`tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdf'], True),
    (r'^final_ours/edm2/sigmaN/(precheck|results|shadow_price|trunc/results)\.json$', 'endpoint-sweep (sigmaN) study table or precheck', ['`sigN_a0p*`'], True),
    (r'^final_ours/edm2/sigmaN/results\.jsonl$', 'results rows of the endpoint-sweep (sigmaN) study', ['`sigN_a0p*`'], True),
    (r'^final_ours/edm2/sigmaN/heldout/endpoints_ref\.json$', 'reference endpoint values of the sigmaN study', ['`sigN_a0p*`'], True),
    (r'^edm2_img512/(logs|running_v2|search/logs|variants/logs|verify|structure/(check|param2x2)|active_set/smoke)/', 'sanity / consistency check output of the EDM2 designs (not a result)', ['check, gate, gate.json'], True),
    (r'^edm2_img512/pmp/shadow_prices\.json$', 'shadow prices (constraint multipliers) of the probed EDM2 controls', ['dJ/dt_N, dJ/dsigma_N, nu'], True),
    (r'^edm2_img512/structure/(check|check_a\d+rand|multipliers/results)\.json$', 'check or summary of the structure-study arms', ['`A4no2` (arm)'], True),
    (r'^edm2_img512/structure/results\.json$', 'results table of the structure study (arms A4all, A4no1-3, A1-A3)', ['`A4no2` (arm)'], True),
    (r'^edm2_img512/(kernel_fix/results_|amogh_list/g)', 'results of the kernel-fix / cost-list probes of the EDM2 designs', ['kf3'], True),
    (r'^edm2_img512/(gits|noguid/gits)/dp\.json$', 'time schedule found by dynamic programming (GITS) for each number of steps', ['GITS'], True),
    (r'^edm2_img512/active_set/', 'active-set analysis of the EDM2 design at one number of steps', ['E1-E11 (final_ours/analysis)'], True),
    (r'^(sit_xl2|flowdcn)/grid/(amed|ld3/N\d+_s\d+|gs|ld3)/.*(meta|gate)', 'settings and run record of a learned-baseline training (AMED / LD3 / GS) on this model', ['AMED (amed_solver, amed_plugin)', 'LD3', 'GS'], True),
    (r'^(sit_xl2|flowdcn)/grid/(gs|ld3|amed)/(gate|meta)', 'gate / meta record of a learned-baseline training (AMED / LD3 / GS) on this model', ['`gate`'], True),
    (r'^(sit_xl2|flowdcn)/grid/(amed|ld3|gs).*', 'run record of a learned-baseline training (AMED / LD3 / GS) on this model', ['AMED (amed_solver, amed_plugin)', 'LD3', 'GS'], True),
    (r'^sit_xl2/adm_eval/scores_adm', 'FID (ADM protocol) of controls on SiT-XL/2, one entry per control; the file or one piece of a split scoring job', ['ADM protocol', 'shard<k>, parts'], True),
    (r'^sit_xl2/(summary|summary_design|controls|bench/\w+|dashboard/results|distribution/summary|persample/summary|unipc_ocgrid/summary|protocol_audit/\w+|dss/dss_sit_params)\.json$', 'summary or audit table of the SiT-XL/2 early studies', [], True),
    (r'^sit_xl2/(sota/(gate|summary)|final_ours/optim/(results|jobs[\w]*)|final_ours/optim/\w+/check/\w+)\.json$', 'optimiser-ablation or solver-comparison bookkeeping of the SiT-XL/2 studies', ['sgd, adam64, lbfgs, Lion'], True),
    (r'^sit_xl2/final_ours/optim/(fdcn/check|sit/check)/', 'optimiser-ablation check output', ['sgd, adam64, lbfgs, Lion', 'check, gate, gate.json'], True),
    (r'^sit_xl2/final_ours/optim/sit/heldout_J', 'held-out cost J of the optimiser-ablation controls', ['held-out J', 'sgd, adam64, lbfgs, Lion'], True),
    (r'^sit_xl2/(sota|rk2|fid|three_weight|distribution)/', 'score or control of an early SiT-XL/2 solver study (training-free solvers, three-weight / distribution variants)', [], True),
    (r'^toy2d_generic/image_smoke', 'smoke test of the generic baseline adapters on an image backbone (short test run)', ['`smoke`'], False),
    (r'^parameterization/(controls|scores)?/?[^/]*$', None, [], True),
]
FIXED_RX = [(re.compile(r), p, t, m) for r, p, t, m in FIXED]

SPECIAL = [
    (r'^core_checks/train_sit_N(\d+)_s(\d+)\.json$', lambda m: ([f'{m.group(1)} steps', f'training seed {m.group(2)}', 'short training run reproducing our sampler (core check)'],
                                                          [TM_N, TM_SEED, 'check, gate, gate.json'], True)),  # (regex on path after results/experiments/, fn(match) -> (phrases, terms, with_model))
    (r'^sit_xl2/sota/results/(fid|mse)_(unipc3|dpmpp2m|dpmpp3m)(_shift\d+)?(?:_N(\d+))?\.json$',
     lambda m: ([f"training-free {LIT[m.group(2)][0]}" + (f' (shifted schedule {m.group(3)[6:]})' if m.group(3) else ''),
                 (f'{m.group(4)} steps' if m.group(4) else 'all step counts'), ('FID score' if m.group(1) == 'fid' else 'paired MSE to the teacher')],
                LIT[m.group(2)][1] + ['N'], True)),
    (r'^sit_xl2/fid/(euler|ab2|ab3)_N(\d+)\.json$',
     lambda m: ([f"training-free {LIT[m.group(1)][0]}", f'{m.group(2)} steps', 'FID score'], LIT[m.group(1)][1] + ['N'], True)),
    (r'^sit_xl2/rk2/results/(heun)_nfe(\d+)\.json$', lambda m: (['training-free Heun solver', f'{m.group(2)} network calls', 'FID score'], LIT['heun'][1] + ['NFE'], True)),
]
SPECIAL_RX = [(re.compile(r), f) for r, f in SPECIAL]


def ctx_extra(e):
    ex = {}
    for rx, d in CTX:
        if re.match(rx, e):
            ex.update(d)
    if re.match(r'^edm2_img512/(structure|pmp)/', e):
        ex.update({'st': ('structure-study control', ['`st_<arm>` (`st_A4no2`)']),
                   'A4no2': ('arm A4no2 (= S2, free endpoint)', ['`A4no2` (arm)']), 'A4all': ('arm A4all (= S2 + fixed endpoint)', ['`A4all`']),
                   'A4no1': ('arm A4no1 (exactness dropped)', ['`A4no1` / `A4no3`']), 'A4no3': ('arm A4no3 (grid coupling dropped)', ['`A4no1` / `A4no3`']),
                   'A4no2o': ('', []), 'A1': ('arm A1 (our full-history family)', ['`A1` (structure arm)']),
                   'A2': ('arm A2 (GS official coordinates)', ['`A3`, `A2`, `A2o` (structure arms)']), 'A3': ('arm A3 (unconstrained GS-class tableau)', ['`A3`, `A2`, `A2o` (structure arms)']),
                   'A2o': ('arm A2o (A2 with our optimiser)', ['`A3`, `A2`, `A2o` (structure arms)'])})
    if re.match(r'^edm2_img512/controls/cs_', e):
        ex.update({'p': ('paired', ['paired vs unpaired (pu_)']), 'u': ('unpaired', ['paired vs unpaired (pu_)'])})
    if re.match(r'^final_ours/analysis/', e):
        ex.update({'jgrad': ('held-out cost gradient dump', ['`pergrad`, `jgrad`, `grads`']), 'test': ('test noises', ['test noise / val noise / calib split']),
                   'val': ('validation noises', ['test noise / val noise / calib split']), 'raw': ('raw (non-EMA) iterate', ['EMA (ema, _ema)']),
                   'fid10k': ('FID-10k part', ['FID-10k val']), 'fid10kmin': ('endpoint set to the FID-10k-best value', ['`fix0p002`, `learned`, `fid10kmin` (E4b)']),
                   'learned': ('endpoint set to the learned value', ['`fix0p002`, `learned`, `fid10kmin` (E4b)']),
                   'fix0p002': ('endpoint fixed at 0.002', ['`fix0p002`, `learned`, `fid10kmin` (E4b)']),
                   'ckpt': ('checkpoint folder', ['it<n> (_it30)']), 'e4b': ('E4b endpoint-analysis control', ['E1-E11 (final_ours/analysis)']),
                   'summary': ('gradient-cancellation summary', ['`ratio`, `cos` (E1)']), 'match': ('matched check', [])})
    return ex


E_MEAN = {'E1': 'gradient cancellation', 'E1b': 'gradient cancellation, finer checkpoints', 'E3': 'pointwise vs distributional error', 'E4': 'endpoint shadow price / sweep',
          'E4b': 'endpoint shadow price / sweep', 'E5': 'order conditions', 'E6': 'which control matters', 'E7': 'control transfer between models',
          'E8': 'minibatch size', 'E9': 'guidance transfer', 'E10': 'paired distance in Inception / latent space', 'E10b': 'paired distance in Inception / latent space',
          'E11': 'MSE vs MMD gradient alignment'}

EXTRA_RX = [
    (re.compile(r'B?E(\d+)([abc]?)'), lambda m: (f'E{m.group(1)}{m.group(2)} analysis control', ['E1-E11 (final_ours/analysis)'] + (['E6a / E6b / E6c (BE6* on SiT)'] if m.group(1) == '6' else []))),
    (re.compile(r'e(\d+)b'), lambda m: ('E4b endpoint-analysis control', ['E1-E11 (final_ours/analysis)'])),
    (re.compile(r'c(\d)'), lambda m: (f'chunk {m.group(1)} of a split job', ['`c0`-`c3` (E4b logs/parts)'])),
    (re.compile(r'(?:B)?(mmd|mse)(fix|free)'), lambda m: (f"{'cubic MMD' if m.group(1) == 'mmd' else 'paired latent MSE'} cost, {'fixed' if m.group(2) == 'fix' else 'free'} endpoint (terminal-cost study)",
                                                         ['`tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdf'])),
    (re.compile(r'sigN'), lambda m: ('endpoint-sweep (sigmaN) control', ['`sigN_a0p*`'])),
    (re.compile(r'tc'), lambda m: ('terminal-cost control', ['`tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdf'])),
    (re.compile(r'[Bb]'), lambda m: ('', [])),
]


def describe(e, kind, d):
    """-> (description, terms) or None"""
    f = e.split('/')[-1]
    stem, ext = strip_ext(f)
    mphrase, mterm, toks = model_ctx(e, stem, d)
    cls_txt, ctm = None, []
    if kind == 'control':
        cls_txt, ctm = control_space_text(naming.classify_control(os.path.join(ROOT, EXP, e), ROOT))
    # special regexes
    for rx, fn in SPECIAL_RX:
        m = rx.match(e)
        if m:
            ph, tm, wm = fn(m)
            desc = ', '.join(([mphrase] if wm and mphrase else []) + ph)
            return desc + '. ' + sub_what(e, kind), ([mterm] if wm and mterm else []) + tm
    # cfg_ablation controls / scores / analysis
    m = re.fullmatch(r'g(\d+\.\d+)_N(\d+)_(mmd|mse)_(free|fixed|S3|S4)_s(\d+)(?:_at(\d+\.\d+))?', stem)
    if m and e.startswith('cfg_ablation/'):
        g, n, cost, sp, seed, at = m.groups()
        spp = {'free': 'S2 full-history space, free endpoint', 'fixed': 'S2 full-history space, fixed endpoint',
               'S3': 'S3 unrestricted-weights space, free endpoint', 'S4': 'S4 unrestricted-causal space, free endpoint'}[sp]
        tm = [MODELS['sit'][1], 'g<cfg> (g1.375, g3.0)', TM_N, TM_SEED, 'part A / B / C / D (CFG study)', TM_MMD if cost == 'mmd' else TM_MSE]
        tm += {'free': ['S2 (S2_full_history)', 'free endpoint'], 'fixed': ['S2 (S2_full_history)', 'fixed endpoint'],
               'S3': ['S3 (S3_unrestricted_weights)', 'free endpoint'], 'S4': ['S4 (S4_unrestricted_causal)', 'free endpoint']}[sp]
        ph = [MODELS['sit'][0], f'trained at CFG {g}', f'{n} steps', 'cubic MMD cost' if cost == 'mmd' else 'paired latent MSE cost', spp, f'training seed {seed}']
        if at:
            ph.append(f'evaluated at CFG {at} without retraining'); tm.append('_at<g> (_at1.375)')
        return ', '.join(ph) + '. ' + sub_what(e, kind), tm
    # cost_feature_ablation shapes
    m = re.fullmatch(r'(reused_)?(sit|edm2)_N(\d+)_s(\d+)_(A[1-4])', stem)
    if m and e.startswith('cost_feature_ablation/'):
        ru, mod, n, seed, arm = m.groups()
        ph = [MODELS[mod][0], f'{n} steps', f'training seed {seed}', CF_ARMS[arm][0] + ' of the cost-class study (Part A)',
              'row reused from an earlier identical-protocol run' if ru else 'trained for this study']
        return ', '.join(ph) + '. ' + sub_what(e, kind), [MODELS[mod][1], TM_N, TM_SEED, 'Part A / Part B (cost/feature)'] + CF_ARMS[arm][1] + (['reused'] if ru else [])
    m = re.fullmatch(r'(sit|edm2)_N(\d+)_mmd_(dino|inception|clip)_(reference|data)_s(\d+)(?:_(val\d+k|\d+k))?', stem)
    if m:
        mod, n, ft, tg, seed, sc = m.groups()
        ph = [MODELS[mod][0], f'{n} steps', f'cubic MMD cost on {FEATS[ft]} features against {TGTS[tg]} (feature-space study, Part B)', f'training seed {seed}']
        tm = [MODELS[mod][1], TM_N, TM_SEED, TM_MMD, 'reference target vs data target', 'Part A / Part B (cost/feature)', '`inception`, `clip` (features)']
        if sc:
            dec = decode_tokens([sc]); ph += dec[0]; tm += dec[1]
        return ', '.join(ph) + '. ' + sub_what(e, kind), tm
    # fixed-name files
    for rx, ph, tm, wm in FIXED_RX:
        if rx.match(e):
            if ph is None:
                break
            if ph == 'ANALYSIS':
                mm = re.match(r'^final_ours/analysis/(E\d+b?)(_guidance)?/', e)
                eid = mm.group(1) + (' guidance transfer' if mm.group(2) else '')
                base = mm.group(1)[:-1] if mm.group(1).endswith('b') and mm.group(1) != 'E4b' and mm.group(1)[:-1] in E_MEAN else mm.group(1)
                meaning = E_MEAN.get(mm.group(1)) or E_MEAN.get(base) or ('which control matters' if mm.group(1) == 'E6' else '')
                what_f = ('job list' if stem.startswith('jobs') else 'held-out cost J of the analysis controls' if stem.startswith('heldout_J')
                          else 'sanity check of the initial controls' if 'init_check' in stem else 'FID / FD-DINOv2 rows' if stem.startswith('results_') or re.match(r'results\d', stem)
                          else 'results table' if stem.startswith(('results', 'seed', 'mmdfix')) else 'results table for this model' if stem in ('sit', 'edm2') else None)
                if what_f is None:
                    return None
                ph = f'analysis {eid}' + (f' ({meaning})' if meaning else '') + f': {what_f}'
            pre = [mphrase] if wm and mphrase else []
            extra = f' (name: {stem})' if re.search(r'^(second_order/out|edm2_img512/active_set|schedule_v|free_euler|optimal_v1|integrity_d0/output|sit_xl2/(controls|summary)|core_checks|control_spaces|cfg_ablation/checks|endpoint/checks|final_ours/poster|final_ours/vggfeat/gradcheck|edm2_img512/(logs|running|search|variants|verify|structure/(check|param)|active|kernel|amogh))', e) else ''
            # free-Euler / second-order files: add model and steps when the name starts with a model token / N
            dec = decode_tokens(toks, ctx_extra(e)) if e.startswith(('free_euler/',)) and mphrase else None
            more = ', '.join(dec[0]) + ', ' if dec else ''
            if cls_txt:
                extra += f'; control space: {cls_txt}'
            return ', '.join(pre) + (', ' if pre else '') + more + ph + extra + '. ' + sub_what(e, kind), ([mterm] if wm and mterm else []) + (dec[1] if dec else []) + tm + ctm
    # toys
    if e.startswith(('toy2d_src/', 'toy2d_generic/', 'toy2d/')):
        r = describe_toy(e, stem, ext, mphrase, mterm)
        return r
    # generic token decoding
    if mphrase is None:
        return None
    ex = ctx_extra(e)
    dec = decode_tokens(toks, ex)
    if dec is None:  # last chance: extra regexes (analysis names)
        ph, tm = [], []
        i = 0
        while i < len(toks):
            h = None
            for k in (3, 2, 1):
                if i + k <= len(toks):
                    key = '_'.join(toks[i:i + k]); h = ex.get(key) or LIT.get(key)
                    if h:
                        i += k; ph.append(h[0]); tm += h[1]; break
            if h:
                continue
            t = toks[i]; ok = False
            for rx, fn in RXC + EXTRA_RX:
                m = rx.fullmatch(t)
                if m:
                    p, ts = fn(m); ph.append(p); tm += ts; ok = True
                    break
            if not ok:
                return None
            i += 1
        dec = (ph, tm)
    ph, tm = dec
    desc = ', '.join([mphrase] + [p for p in ph if p])
    tms = ([mterm] if mterm else []) + tm
    if cls_txt:
        desc += f'; control space: {cls_txt}'
        tms += ctm
    return desc + '. ' + sub_what(e, kind), tms


def describe_toy(e, stem, ext, mphrase, mterm):
    tmb = ['`toy_<ds>_flow` / `toy_<ds>_diffusion`']
    names = {'ours': 'our learned sampler', 'euler': 'training-free Euler solver', 'ipndm': 'training-free iPNDM solver',
             'dpmpp2m': 'training-free DPM-Solver++ 2M solver', 'gits': 'GITS baseline', 'gs': 'GS baseline', 'ld3': 'LD3 baseline',
             'dss': 'DSS baseline', 'bezier': 'BezierFlow baseline', 'amed': 'AMED baseline'}
    if e.startswith(('toy2d_src/', 'toy2d_generic/')) and 'toy_' in e:
        m = re.fullmatch(r'N(\d+)_s(\d+)', stem)
        if m:
            return f'{mphrase}, {m.group(1)} steps, training seed {m.group(2)}, our learned sampler (S2 full-history space, free endpoint). The file stores the learned sampler coefficients (a control), not a score.', \
                tmb + [TM_N, TM_SEED, 'S2 (S2_full_history)', 'free endpoint']
        m = re.fullmatch(r'(\w+?)\.ctl', stem)
        if m and m.group(1) in names:
            return f'{mphrase}, control read off from the {names[m.group(1)]} (tableau read-off). The file stores the learned sampler coefficients (a control), not a score.', \
                tmb + ['readoff', 'tableau']
        if ext == '.ctl.json' and stem in names:
            return f'{mphrase}, control read off from the {names[stem]} (tableau read-off). The file stores the learned sampler coefficients (a control), not a score.', tmb + ['readoff', 'tableau']
        if stem in names:
            return f'{mphrase}, {names[stem]}, W2 and sliced-W2 distance to true data with the floor. The file stores sample-quality scores of that sampler (W2 for the 2-D toys).', tmb + ['W2, SW2, floor_w2']
        return None
    if e.startswith('toy2d_generic/image_smoke'):
        return None
    if e.startswith('toy2d/'):
        tm = ['toy2d, toy2d_src, toy2d_generic']
        m = re.fullmatch(r'(flow|diffusion)_(euler|ipndm|dpmpp2m|gits|bezier|dss|gs|ld3|amed)(\d*)_data_(\d+)', stem)
        if m:
            steps = f' with {m.group(3)} steps' if m.group(3) else ''
            return f'{mphrase}, cached W2 value of {m.group(2)}{steps} on the {m.group(1)} teacher (data set {m.group(4)}). The file is a cache of W2 values, not a result table.', tm + ['W2, SW2, floor_w2']
        m = re.fullmatch(r'(flow|diffusion)_(amed|gas|gits|gs|ld3|ours|dpmpp|ipndm|bezier|dss|euler\d*)_(data|ref)_(\d+)', stem)
        if m:
            tgt = 'true data' if m.group(3) == 'data' else 'the teacher samples (ref)'
            return f'{mphrase}, cached W2 value of {m.group(2)} on the {m.group(1)} teacher against {tgt} (set {m.group(4)}). The file is a cache of W2 values, not a result table.', tm + ['W2, SW2, floor_w2', '`ref` / reference solver']
        m = re.fullmatch(r'floor_(\d+)_None', stem)
        if m:
            return f'{mphrase}, cached W2 floor (W2 between two fresh data samples) for set {m.group(1)}. The file is a cache of W2 values, not a result table.', tm + ['W2, SW2, floor_w2']
        m = re.fullmatch(r'(diffusion|flow)_s(\d+)', stem)
        if m and 'matched_mse' in e:
            return f'{mphrase}, {m.group(1)} teacher, seed {m.group(2)}: sampler trained with MSE matched to the main run (diagnostic), with W2. The file stores a diagnostic of that sampler.', tm + [TM_MSE]
        m = re.fullmatch(r'val_(flow|diffusion)_(bwm\d+(?:\.\d+)?|bwcur)_bs(\d+)_it(\d+)', stem)
        if m:
            bw = 'the current bandwidth' if m.group(2) == 'bwcur' else f'bandwidth multiplier {m.group(2)[3:]}'
            return f'{mphrase}, {m.group(1)} teacher, validation diagnostic with {bw}, batch {m.group(3)}, {m.group(4)} iterations. The file stores a diagnostic of that sampler.', tm
        m = re.fullmatch(r'results_all_lr(\d+\.\d+)_it(\d+)', stem)
        if m:
            return f'{mphrase}, all-method results of the frozen toy (learning rate {m.group(1)}, {m.group(2)} iterations). The file is a table of result rows.', tm + ['lr0.5 / lr1 / lr2']
        if stem == 'w2_results':
            return f'{mphrase}, W2 results of the frozen toy for the flow and diffusion teachers, with the floor. The file is a table of result rows.', tm + ['W2, SW2, floor_w2']
        if stem == 'nets_choice':
            return f'{mphrase}, choice of the teacher networks. The file is bookkeeping.', tm
    return None


def descr_or_unknown(e, kind, d):
    try:
        r = describe(e, kind, d)
    except Exception as ex_:  # keep going; the file becomes unknown
        r = None
    stem = strip_ext(e.split('/')[-1])[0]
    if r is None:
        return f'unknown (stem {stem})', [], False
    return r[0], r[1], True


# ------------------------------------------------------------------ archive groups
OLD_TOPS = {'edm2_img512', 'sit_xl2', 'flowdcn', 'edm_cifar', 'edm_ffhq_afhq', 'final_ours'}
CURRENT_NO_REGISTRY = {'integrity_d0', 'control_spaces'}  # current work without registry rows yet: never archived by the no-row rule
REG_UNITS = defaultdict(int)  # unit -> number of registry-fed files


def unit_of(e):
    parts = e.split('/')
    if parts[0] in OLD_TOPS and len(parts) > 2:
        return '/'.join(parts[:2])
    if parts[0] in OLD_TOPS:
        return parts[0] + '/(root files)'
    return parts[0]


GROUPS = [  # (key, folder / pattern, what it was, why archived)
    ('oldvgg', 'results/experiments/pixel_gap/**/*oldvgg*',
     'Pixel-gap controls and scores trained with the earlier pipeline\'s VGG16-feature cost (`oldvgg`, the surviving controls of that pipeline).',
     'finished step-3 feature-space attempt of the pixel-gap study, not on the tracker as its own row (VGG16 / oldvgg is only an archived feature option in the glossary).'),
    ('sigmaN_edit', 'results/experiments/final_ours/edm2/sigmaN/**/*epi*, *epii*',
     'Endpoint edits of trained EDM2 controls: epi = only a_N overwritten, epii = a_N overwritten and the last B row rescaled.',
     'diagnostic edit (not a retrained sampler); superseded by the retrained fixed-endpoint sweep and by the endpoint study (results/experiments/endpoint).'),
    ('sigmaN_rest', 'results/experiments/final_ours/edm2/sigmaN/ (files not fed to a registry row)',
     'Early endpoint-sweep study on EDM2: retrained controls with a_N fixed at 0.002 ... 0.1, held-out costs, truncation checks, shadow price.',
     'finished study; its tracked numbers are registry rows (kept at their status), the rest are intermediate files; the later endpoint study (results/experiments/endpoint) treats the same question.'),
    ('refree', 'results/experiments/refree_cost/ (files not fed to a registry row)',
     'Reference-free cost check: rank correlation of the cost with FID per noise level.',
     'finished diagnostic study; the rows that matter are registry rows (diagnostic) and keep that status.'),
    ('second_order', 'results/experiments/second_order/',
     'Second-order (Hessian) intermediate outputs: finite-difference and Hessian-vector checks, scaled targets, maps for S2 / A4no2 controls.',
     'finished study with no registry row; intermediate outputs only.'),
    ('old_designs', 'old controls (config D_* or V_*) under results/experiments/{edm2_img512,edm_cifar,edm_ffhq_afhq,sit_xl2,flowdcn}/ not fed to a registry row',
     'Old S1 runs and other pre-tableau designs: EDM-family `ours3` (3-output history, fixed endpoint, S1 plus xi / free-end / cfg variants) and the full-history `as_full` / `dss` family on fixed endpoint; on SiT / FlowDCN the velocity-band `ours3` / `ours2` / `tonly` / `wonly` / `dss` designs.',
     'superseded by the tableau form (S2, free endpoint, FINAL A/B = `final_ours`); old S1 runs predate the current control spaces.'),
    ('final_nonselected', 'results/experiments/final_ours/<model>/**/controls/ (controls not fed to a registry row)',
     'final_ours controls that were not selected: candidate A (CLS cost) when B won, and non-EMA / non-selected iterates (plain and `_final`) of the candidates.',
     'selection losers: the winner per run is chosen by FID-10k on validation noise (see selection.json); only the selected control feeds the registry.'),
    ('toy2d_frozen', 'results/experiments/toy2d/<dataset>/{w2cache,diag}/ and per-dataset result files',
     'Caches of W2 values, bandwidth / matched-MSE diagnostics and result files of the frozen original 2-D toy.',
     'the 2-D toy is frozen (scripts unchanged); current toy results are in toy2d_src. Only the rows quoted by the registry are kept at their status.'),
    ('no_registry_unit', 'results/experiments/<folder>/ with no file fed to any registry row (list per folder in the table below)',
     'Experiment folders or old sub-studies whose results appear in no registry row (per-folder list below).',
     'finished study not on the tracker / registry.'),
]
GDESC = {g[0]: g for g in GROUPS}


CURRENT = {'endpoint', 'cfg_ablation', 'cost_feature_ablation', 'pixel_gap'}
COMPANION = {'analysis', 'heldout', 'mmd', 'sens', 'sens_batch', 'checks'}


def archive_group(e, kind, rec_config):
    parts = e.split('/')
    f = parts[-1]
    top = parts[0]
    if 'oldvgg' in f:
        return 'oldvgg'
    if e.startswith('final_ours/edm2/sigmaN/'):
        return 'sigmaN_edit' if re.search(r'(^|_)epii?(_|\.)', f) else 'sigmaN_rest'
    if top == 'refree_cost':
        return 'refree'
    if top == 'second_order':
        return 'second_order'
    if top in CURRENT_NO_REGISTRY:
        return None
    if REG_UNITS.get(unit_of(e), 0) == 0:
        return 'no_registry_unit'
    if kind == 'control' and top in ('edm2_img512', 'edm_cifar', 'edm_ffhq_afhq', 'sit_xl2', 'flowdcn') and rec_config and rec_config[0] in 'DV':
        return 'old_designs'
    if kind == 'control' and top == 'final_ours' and parts[1] in ('sit', 'flowdcn', 'edm2', 'cifar', 'ffhq', 'afhq'):
        return 'final_nonselected'
    if top == 'toy2d':
        return 'toy2d_frozen'
    return None


def main():
    # registry units
    for p in FILES:
        if p in FEED and p.startswith(EXP):
            REG_UNITS[unit_of(p[len(EXP):])] += 1
    rows = []
    for p in FILES:
        e = p[len(EXP):] if p.startswith(EXP) else p
        d = load(p) if p.endswith(('.json', '.jsonl')) else None
        kind = kind_of(e) if p.startswith(EXP) else 'other'
        desc, terms, ok = descr_or_unknown(e, kind, d)
        feeds = FEED.get(p, [])
        sts = {s for _, s in feeds}
        config = None
        if kind == 'control' and ok:
            config = naming.classify_control(os.path.join(ROOT, p), ROOT).get('config')
        grp = None
        if feeds:
            status = 'canonical' if 'canonical' in sts else 'superseded' if 'superseded' in sts else 'diagnostic' if 'diagnostic' in sts else 'unknown'
        else:
            grp = archive_group(e, kind, config)
            status = 'archive' if (grp and ok) else 'unknown'
            if grp and not ok:
                grp = None
            parts = e.split('/')
            if status == 'unknown' and ok and parts[0] in CURRENT and len(parts) > 2 and parts[1] in COMPANION:
                status = 'diagnostic'  # held-out / sensitivity / analysis / check measurements next to registry runs
        tl = []
        for t in terms:
            tt = term(t)
            if tt not in tl:
                tl.append(tt)
        rows.append(dict(path=p, kind=kind, plain_description=desc, glossary_terms=';'.join(tl), status=status,
                         registry_rows=';'.join(sorted({r for r, _ in feeds})), internal_code=strip_ext(os.path.basename(p))[0], group=grp, exp=e.split('/')[0]))
    return rows


def write_outputs(rows, out_csv, out_md):
    cols = ['path', 'kind', 'plain_description', 'glossary_terms', 'status', 'registry_rows', 'internal_code']
    with open(out_csv + '.tmp', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    os.replace(out_csv + '.tmp', out_csv)
    # README
    grp_rows = defaultdict(list)
    for r in rows:
        if r['group']:
            grp_rows[r['group']].append(r)
    L = ['# Archive groups (labels only)', '',
         'Nothing was moved, renamed or deleted. "archive" is a label in `docs/NAME_MAP.csv` (column `status`) and nothing else: every file below',
         'is still at its original path under `results/`. Generated by `results/experiments/integrity_d0/scripts/build_name_map.py` (counts are read at run time).',
         '',
         'A file is labelled archive only if it feeds no row of `docs/REGISTRY.csv` AND belongs to one of the groups below AND its stem could be decoded.',
         'Files that feed a registry row keep that row\'s status (canonical / superseded / diagnostic), even when they sit in a folder listed here.', '']
    for key, pat, what, why in GROUPS:
        rs = grp_rows.get(key, [])
        L += [f'## {pat}', f'- files: {len(rs)}' + (' (every file of this kind feeds a registry row, so each keeps the registry status)' if not rs else ''), f'- what it was: {what}', f'- why archived: {why}']
        if key == 'no_registry_unit':
            c = Counter()
            for r in rs:
                c[unit_of(r['path'][len(EXP):])] += 1
            L += ['- folders (files each):'] + [f'  - `results/experiments/{u}`: {n}' for u, n in sorted(c.items())]
        else:
            c = Counter('/'.join(r['path'].split('/')[2:4]) for r in rs)
            if c:
                L += ['- spread (folder: files):'] + [f'  - `results/experiments/{u}`: {n}' for u, n in sorted(c.items())]
        L.append('')
    L += ['## Not archived on purpose',
          '- `results/experiments/integrity_d0` and `results/experiments/control_spaces`: current work whose rows are not in the registry yet; their files stay `unknown` until a row exists.',
          '- Unregistered files of the current studies (endpoint, cfg_ablation, cost_feature_ablation, pixel_gap) that are not in a group above stay `unknown` (they are companions of registry files: held-out / sensitivity analyses, checks, bookkeeping).', '']
    with open(out_md + '.tmp', 'w') as fh:
        fh.write('\n'.join(L))
    os.replace(out_md + '.tmp', out_md)


if __name__ == '__main__':
    rows = main()
    if '--dry' in sys.argv:
        c = Counter(r['status'] for r in rows)
        print(len(rows), dict(c), 'missing glossary terms:', sorted(MISSING_TERMS))
        unk = Counter()
        for r in rows:
            if r['plain_description'].startswith('unknown (stem'):
                unk[(os.path.dirname(r['path']), re.sub(r'\d+', 'N', r['path'].split('/')[-1]))] += 1
        for k, v in sorted(unk.items()):
            print(v, k)
    else:
        write_outputs(rows, 'docs/NAME_MAP.csv', 'results/ARCHIVE_README.md')
        c = Counter(r['status'] for r in rows)
        print(len(rows), dict(c), 'missing glossary terms:', sorted(MISSING_TERMS))
