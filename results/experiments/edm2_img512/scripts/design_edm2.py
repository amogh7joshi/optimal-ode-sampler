"""Design the Adams-form OC solver on EDM2-S ImageNet-512 guid-fid (latent space), single stage from the DDIM init on the EDM rho-7 grid.
Objectives: dino_mmd (dino + mmd, each normalised by its init val value) | dino_rbf (same with the RBF-MMD of tv_terms mmd_rbf) | mse (terminal latent MSE to the Heun-64 teacher) | l1 (paired latent L1) | dino (paired squared distance of L2-normalised DINOv2-B/14 CLS of decoded x_N and decoded teacher) | mmd (unbiased poly-kernel MMD^2 between DINOv2-B/14 features of VAE-decoded 512 images and the teacher bank).
--xi adds per-step evaluation-time offsets (evaluation sigma s_k exp(xi_k), init 0). Adam through the unrolled rollout (+ decode/DINO) with grad checkpointing,
wall-time budget (val included), best-on-validation (init included). Writes controls/<name>.json."""
import collections
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oc_edm2 as oc  # noqa: E402
import running_terms as rt  # noqa: E402
import spaces as sp  # noqa: E402
import tv_terms as tv  # noqa: E402

DEV = 'cuda'


@dataclass
class Args:
    name: str = ''
    method: str = ''
    n: int = 4
    init: str = 'ddim'
    objective: str = 'mse'
    space: str = 'dinob'
    xi: bool = False
    family: str = 'ours3'
    log_time: bool = False
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    lr_xi: float = 0.02
    budget_s: float = 1500.0
    max_iters: int = 0
    val_every_s: float = 120.0
    seed: int = 123
    batch: int = 64
    dchunk: int = 2
    refs_dir: str = str(oc.REFS)
    calib_split: str = 'calib'
    test_split: str = 'test'
    out_dir: str = str(oc.CONTROLS)
    running: str = 'none'
    lam_run: float = 0.0
    lam_select: str = ''
    sub_steps: int = 8
    traj: str = str(rt.TRAJ)
    variants: bool = False
    lr_cosine: bool = False
    ema_decay: float = 0.95
    snap_iters: str = '30'
    sched: str = 'softmax'
    free_end: bool = False
    free_start: bool = False
    gen_bank: int = 0
    snr_batches: int = 16
    cfg_ctl: bool = False


def sigmas_of(w, sched, ln=None, l0=None):
    """softmax: A1 log-sigma fractions (ln / l0: learned log sigma_N / log sigma_0 replace log SIGMA_MIN / log SIGMA_MAX); loga: free log sigma_1..sigma_{N-1} between the fixed ends."""
    if sched == 'softmax':
        if ln is None and l0 is None:
            return oc.sigmas_from_w(w)
        frac = torch.cumsum(torch.softmax(w, 0), 0)
        if l0 is not None:
            a, b = l0.reshape(1), oc.LOG_MIN if ln is None else ln
            return torch.cat([a, a + frac * (b - a)]).exp()
        return torch.cat([torch.full((1,), oc.LOG_MAX, dtype=w.dtype, device=w.device), oc.LOG_MAX + frac * (oc.LOG_MIN - oc.LOG_MAX) + frac * (ln - oc.LOG_MIN)]).exp()
    ends = lambda v: torch.full((1,), v, dtype=w.dtype, device=w.device)
    return torch.cat([ends(oc.SIGMA_MAX), w.exp(), ends(oc.SIGMA_MIN)])


def clone_or_none(t):
    return None if t is None else t.detach().clone()


def write_variant(res, out_dir, tag, w, C, xi, sched='softmax', ln=None, l0=None, cfg=None):
    """Sibling control <name>_<tag>.json with the given controls (test metrics belong to the best iterate and are dropped)."""
    sig = sigmas_of(w, sched, ln, l0)
    v = {k: x for k, x in res.items() if not k.startswith('test_') and k != 'log'}
    v.update(name=f"{res['name']}_{tag}", method=f"{res['method']}_{tag}", variant=tag, dt=(torch.softmax(w, 0) if sched == 'softmax' else -torch.diff(sig.log()) / (sig[0] / sig[-1]).log()).tolist(), sigmas=sig.tolist(), C=C.tolist(),
             xi=xi.tolist() if xi is not None else None, eval_sigmas=(sig[:-1] * xi.exp()).tolist() if xi is not None else None)
    if cfg is not None:
        v['cfg_w'] = cfg.tolist()
    json.dump(v, open(f'{out_dir}/{v["name"]}.json', 'w'), indent=1)


def extra(stored, xi, ln, l0):
    """(ln, l0) entries of a stored [w, C, xi?, ln?, l0?] list."""
    k = 2 + (xi is not None)
    return (stored[k] if ln is not None else None), (stored[k + (ln is not None)] if l0 is not None else None)


def family_mask(family, n):
    """Free C entries: ours3 (C[k,k-1], C[k,k-2]) | full (all strictly-lower entries, DSS form) | ours3+i-j,i-j (ours3 plus the listed C[i,j])."""
    if family == 'full':
        return torch.tril(torch.ones(n, n, device=DEV), -1)
    base, _, extra = family.partition('+')
    if base != 'ours3':
        raise ValueError(family)
    m = oc.mask(n)
    for e in filter(None, extra.split(',')):
        i, j = map(int, e.split('-'))
        assert 0 <= j < i < n, e
        m[i, j] = 1.0
    return m


def load_split(ctx, refs_dir, split):
    d = torch.load(f'{refs_dir}/{split}.pt')
    noise, labels = oc.seed_inputs(ctx['net'], d['seeds'])
    assert torch.equal(labels.argmax(1).cpu(), d['labels']), split
    return noise, labels, d['ref'].to(DEV)


@torch.no_grad()
def sample(ctx, noise, labels, sig, C, xi, batch):
    return torch.cat([oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], noise[i:i + batch], labels[i:i + batch], sig, C, xi) for i in range(0, len(noise), batch)])


def evaluate(ctx, split, bank, sig, C, xi, batch, terms, ref_feats=None, tvs=None, sf=None):
    noise, labels, ref = split
    z = sample(ctx, noise, labels, sig, C, xi, batch)
    out = {}
    if 'mse' in terms:
        out['mse'] = float((z - ref).pow(2).mean())
    if 'l1' in terms:
        out['l1'] = float((z - ref).abs().mean())
    if 'dino' in terms:
        out['dino'] = float((ctx['feat'](z) - ref_feats).pow(2).sum(1).mean())
    if 'sp' in terms:
        out['sp'] = float((sf(z) - ref_feats).pow(2).sum(1).mean())
    if 'spmmd' in terms:
        out['spmmd'] = float(oc.mmd2(sf(z).double(), sf.bank.double()))
    if 'mmd3n' in terms:
        out['mmd3n'] = float(oc.mmd3n(ctx['feat'](z), bank))
    if 'mmd' in terms:
        out['mmd'] = float(oc.mmd2(ctx['feat'](z), bank))
    for t in terms:
        if t in tv.TV_OBJECTIVES:
            out[t] = float(tv.tv_loss(t, ctx['feat'](z, patch=t == 'mmd_patch'), labels.argmax(1), tvs))
    return out


def val_score(out, obj, nrms):
    """Selection metric: the objective's value, or for dino_mmd sum_k term_k / term_k(init, val)."""
    return sum(out[k] / nrms[k] for k in nrms) if nrms else out[obj]


def patch_bank(ctx, refs_dir):
    """[CLS ; mean patch] features of the bank teacher latents, cached next to the bank."""
    p = Path(refs_dir) / 'bank_patch.pt'
    if not p.exists():
        torch.save(ctx['feat'](torch.load(f'{refs_dir}/bank.pt')['ref'].to(DEV), patch=True).cpu(), p)
    return torch.load(p).to(DEV)


def grad_snr(ctx, cal, tvs, w0, C0, M, mem, nb, mb=32):
    """||mean g|| / sqrt(mean ||g - mean g||^2) of the (w, C) gradient of the V6 RBF cost over nb minibatches of mb calib noises (as kernel_fix grad_snr); mem: frozen generated-feature bank (C3 estimator) or None (unbiased mmd_rbf)."""
    gen = torch.Generator().manual_seed(0)
    gs = []
    for _ in range(nb):
        idx = torch.randperm(len(cal[0]), generator=gen)[:mb].to(DEV)
        w, C = w0.clone().requires_grad_(True), C0.clone().requires_grad_(True)
        z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], cal[0][idx], cal[1][idx], oc.sigmas_from_w(w), C * M, grad=True)
        f = ctx['feat'](z, grad=True, chunk=2)
        loss = tv.tv_loss('mmd_rbf', f, None, tvs) if mem is None else tv.rbf_bank_loss(f, tvs, mem)
        gs.append(torch.cat([v.flatten() for v in torch.autograd.grad(loss, [w, C])]).double())
    g = torch.stack(gs)
    mean = g.mean(0)
    return float(mean.norm() / (g - mean).pow(2).sum(1).mean().sqrt())


def main(args: Args, ctx=None):
    t_start = time.time()
    name = args.name or f"{args.objective}{'xi' if args.xi else ''}_N{args.n}"
    torch.manual_seed(args.seed)
    ctx = ctx or oc.load_ctx(DEV)
    torch.cuda.reset_peak_memory_stats()
    cal = load_split(ctx, args.refs_dir, args.calib_split)
    val = load_split(ctx, args.refs_dir, 'val')
    bank = torch.load(f'{args.refs_dir}/bank.pt')['feats'].to(DEV)
    obj = args.objective
    paired = obj in ('l1', 'dino', 'dino_mmd', 'dino_rbf')
    tvo = 'mmd_rbf' if obj == 'dino_rbf' else obj
    sf = sp.SpaceFeat(ctx, args.space, args.refs_dir) if obj in ('sp', 'spmmd') else None
    tvs = None
    if tvo in tv.TV_OBJECTIVES:
        tvb = bank
        if obj == 'mmd_patch':
            tvb = patch_bank(ctx, args.refs_dir)
        tvs = tv.tv_state(tvo, tvb, torch.load(f'{args.refs_dir}/bank.pt')['labels'].to(DEV))
    calf = ctx['feat'](cal[2]) if obj in ('dino', 'dino_mmd', 'dino_rbf') else sf(cal[2]) if obj == 'sp' else None
    valf = ctx['feat'](val[2]) if obj in ('dino', 'dino_mmd', 'dino_rbf') else sf(val[2]) if obj == 'sp' else None
    M = family_mask(args.family, args.n)
    w0, C0, xi0 = oc.init_params(args.init, args.n)
    if args.sched == 'loga':
        assert args.init == 'ddim'
        w0 = np.log(oc.rho_sigmas(args.n)[1:args.n])
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    groups = [{'params': [w], 'lr': args.lr_h}, {'params': [Cf], 'lr': args.lr_c}]
    xi = None
    if args.xi:
        xi = torch.tensor(xi0, dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({'params': [xi], 'lr': args.lr_xi})
    ln = None
    if args.free_end:
        assert args.sched == 'softmax'
        ln = torch.tensor(math.log(oc.SIGMA_MIN), dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({'params': [ln], 'lr': args.lr_h})
    l0 = None
    if args.free_start:
        assert args.sched == 'softmax'
        l0 = torch.tensor(oc.LOG_MAX, dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({'params': [l0], 'lr': args.lr_h})
    cfg = None
    if args.cfg_ctl:
        cfg = torch.full((args.n,), float(ctx['w']), dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({'params': [cfg], 'lr': args.lr_c})
        ctx = dict(ctx, w=cfg)
    mem = collections.deque(maxlen=args.gen_bank) if args.gen_bank else None
    opt = torch.optim.Adam(groups)
    base_lrs = [g['lr'] for g in opt.param_groups]
    run = args.running != 'none'
    lam_run, lam_vals, teach, rnorm = args.lam_run, None, None, None
    if run:
        assert args.running in rt.RUNNING, args.running
        if args.lam_select:
            lam_run, lam_vals = rt.select_lam(args.lam_select, args.out_dir)
        teach = rt.load_teacher(args.traj, args.running) if args.running != 'C7' else None
        rnorm = rt.running_init(ctx, args.running, val, sigmas_of(w.detach(), args.sched, clone_or_none(ln), clone_or_none(l0)), (Cf * M).detach(), None if xi is None else xi.detach(), teach, args.sub_steps)
        print(f'{name} running {args.running} lam={lam_run} init={rnorm:.6g} sweep={lam_vals}', flush=True)
    terms_of = ['dino', 'mmd'] if obj == 'dino_mmd' else ['dino', 'mmd_rbf'] if obj == 'dino_rbf' else [obj]
    v0d = evaluate(ctx, val, bank, sigmas_of(w.detach(), args.sched, clone_or_none(ln), clone_or_none(l0)), (Cf * M).detach(), None if xi is None else xi.detach(), args.batch, terms_of, valf, tvs, sf)
    nrms = {k: max(abs(v0d[k]), 1e-12) for k in terms_of} if obj in ('dino_mmd', 'dino_rbf') else None
    v0 = val_score(v0d, obj, nrms)
    norm = max(abs(v0), 1e-12)
    best = (v0, w.detach().clone(), (Cf * M).detach().clone(), None if xi is None else xi.detach().clone(), 0)
    best_ln, best_l0, best_cfg = clone_or_none(ln), clone_or_none(l0), clone_or_none(cfg)
    log = [(0, None, v0) + ((0.0,) if args.log_time else ())]
    print(f'{name} init val {obj}={v0:.6g}', flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    snaps, snap_store, ema = {int(x) for x in args.snap_iters.split(',') if x}, {}, None
    t0, it, t_train, t_last_val = time.time(), 0, 0.0, time.time()
    while time.time() - t0 < args.budget_s and (args.max_iters == 0 or it < args.max_iters):
        t1 = time.time()
        idx = torch.randperm(len(cal[0]), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        sig_it = sigmas_of(w, args.sched, ln, l0)
        traj = [] if run else None
        z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], cal[0][idx], cal[1][idx], sig_it, Cf * M, xi, grad=True, traj=traj)
        if obj == 'mse':
            loss = (z - cal[2][idx]).pow(2).mean() / norm
        elif obj == 'l1':
            loss = (z - cal[2][idx]).abs().mean() / norm
        elif obj == 'dino':
            loss = (ctx['feat'](z, grad=True, chunk=args.dchunk) - calf[idx]).pow(2).sum(1).mean() / norm
        elif obj == 'dino_mmd':
            fz = ctx['feat'](z, grad=True, chunk=args.dchunk)
            loss = (fz - calf[idx]).pow(2).sum(1).mean() / nrms['dino'] + oc.mmd2(fz, bank) / nrms['mmd']
        elif obj == 'dino_rbf':
            fz = ctx['feat'](z, grad=True, chunk=args.dchunk)
            loss = (fz - calf[idx]).pow(2).sum(1).mean() / nrms['dino'] + tv.tv_loss('mmd_rbf', fz, cal[1][idx].argmax(1), tvs) / nrms['mmd_rbf']
        elif obj == 'mmd':
            loss = oc.mmd2(ctx['feat'](z, grad=True, chunk=args.dchunk), bank) / norm
        elif obj == 'mmd3n':
            loss = (oc.mmd3n(ctx['feat'](z, grad=True, chunk=args.dchunk), bank) / norm).float()
        elif obj == 'sp':
            loss = (sf(z, grad=True, chunk=args.dchunk) - calf[idx]).pow(2).sum(1).mean() / norm
        elif obj == 'spmmd':
            loss = (oc.mmd2(sf(z, grad=True, chunk=args.dchunk).double(), sf.bank.double()) / norm).float()
        elif obj == 'mmd_rbf' and args.gen_bank:
            fz = ctx['feat'](z, grad=True, chunk=args.dchunk)
            loss = tv.rbf_bank_loss(fz, tvs, list(mem)) / norm
            mem.append(fz.detach())
        else:
            loss = tv.tv_loss(obj, ctx['feat'](z, grad=True, chunk=args.dchunk, patch=obj == 'mmd_patch'), cal[1][idx].argmax(1), tvs) / norm
        if run:
            rterm = rt.running_term(args.running, ctx, cal[1][idx], traj, z, sig_it, teach, args.sub_steps) / rnorm
            loss = loss + lam_run * rterm
        loss.backward()
        if args.lr_cosine:
            for g, b in zip(opt.param_groups, base_lrs):
                g['lr'] = b * 0.5 * (1 + math.cos(math.pi * min((time.time() - t0) / args.budget_s, 1.0)))
        opt.step()
        if args.variants:
            cur = [w.detach(), (Cf * M).detach()] + ([xi.detach()] if xi is not None else []) + ([ln.detach()] if ln is not None else []) + ([l0.detach()] if l0 is not None else []) + ([cfg.detach()] if cfg is not None else [])
            ema = [c.clone() for c in cur] if it == 0 else [args.ema_decay * e + (1 - args.ema_decay) * c for e, c in zip(ema, cur)]
            if it + 1 in snaps:
                snap_store[it + 1] = [c.clone() for c in cur]
        torch.cuda.synchronize()
        t_train += time.time() - t1
        it += 1
        last = time.time() - t0 >= args.budget_s or it == args.max_iters
        if time.time() - t_last_val >= args.val_every_s or last:
            t_last_val = time.time()
            wd, Cd, xd = w.detach().clone(), (Cf * M).detach().clone(), None if xi is None else xi.detach().clone()
            v = val_score(evaluate(ctx, val, bank, sigmas_of(wd, args.sched, clone_or_none(ln), clone_or_none(l0)), Cd, xd, args.batch, terms_of, valf, tvs, sf), obj, nrms)
            log.append((it, float(loss), v) + ((time.time() - t0,) if args.log_time else ()))
            print(f'{name} it={it} loss={float(loss):.4f}{f" run={float(rterm):.4f}" if run else ""} val {obj}={v:.6g} s/iter={t_train / it:.2f} peak_GB={torch.cuda.max_memory_allocated() / 2**30:.1f} {time.time() - t0:.0f}s', flush=True)
            if v < best[0]:
                best = (v, wd, Cd, xd, it)
                best_ln, best_l0, best_cfg = clone_or_none(ln), clone_or_none(l0), clone_or_none(cfg)
    vbest, wd, Cd, xd, best_it = best
    sig = sigmas_of(wd, args.sched, best_ln, best_l0)
    if cfg is not None:
        ctx = dict(ctx, w=best_cfg)
    tsplit = load_split(ctx, args.refs_dir, args.test_split)
    test = evaluate(ctx, tsplit, bank, sig, Cd, xd, args.batch, ['mse', 'mmd'] + (['l1', 'dino'] if paired else []) + ([tvo] if tvs or sf else []), ctx['feat'](tsplit[2]) if paired else sf(tsplit[2]) if obj == 'sp' else None, tvs, sf)
    gpu_min = (time.time() - t_start) / 60
    res = dict(name=name, method=args.method or f'ours_{name}', family=args.family, n=args.n, init=args.init, objective=obj, xi_enabled=args.xi, mb=args.mb,
               sched=args.sched, free_end=args.free_end, free_start=args.free_start, lr_h=args.lr_h, lr_c=args.lr_c, lr_xi=args.lr_xi if args.xi else None, seed=args.seed, budget_s=args.budget_s, iters=it, best_it=best_it,
               val_init=v0, val_best=vbest, s_per_iter=t_train / max(it, 1), peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
               n_params=int(args.n + M.sum().item() + (args.n if args.xi else 0)), dt=(torch.softmax(wd, 0) if args.sched == 'softmax' else -torch.diff(sig.log()) / (sig[0] / sig[-1]).log()).tolist(), sigmas=sig.tolist(), C=Cd.tolist(),
               xi=xd.tolist() if xd is not None else None, eval_sigmas=(sig[:-1] * xd.exp()).tolist() if xd is not None else None,
               test_mse=test['mse'], test_mmd=test['mmd'], **({f'test_{k}': test[k] for k in ('l1', 'dino')} if paired else {}), **({f'test_{tvo}': test[tvo]} if tvs or sf else {}), space=args.space, gpu_min=gpu_min, gpu_min_total=gpu_min, calib_n=len(cal[0]), val_n=len(val[0]),
               teacher=oc.TEACHER, teacher_nfe_per_sample=oc.TEACHER_NFE, teacher_samples=len(cal[0]) + len(val[0]) + len(bank),
               **(dict(running=args.running, lam_run=lam_run, lam_sweep=lam_vals, running_init=rnorm, **rt.describe(args.running, args.n, args.sub_steps)) if run else {}),
               dino='DINOv2 ViT-B/14 CLS (objective; eval FD-DINOv2 uses ViT-L/14)', guidance=oc.GUIDANCE_NOTE, refs_dir=args.refs_dir, log=log)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if cfg is not None:
        res['cfg_w'] = best_cfg.tolist()
    if args.gen_bank:
        res.update(gen_bank=args.gen_bank, gen_bank_size=sum(len(m) for m in mem), snr_batches=args.snr_batches,
                   grad_snr=grad_snr(ctx, cal, tvs, w.detach(), (Cf * M).detach(), M, list(mem), args.snr_batches), grad_snr_unbiased=grad_snr(ctx, cal, tvs, w.detach(), (Cf * M).detach(), M, None, args.snr_batches))
        print(f"{name} grad_snr bank={res['grad_snr']:.4g} unbiased={res['grad_snr_unbiased']:.4g}", flush=True)
    json.dump(res, open(f'{args.out_dir}/{name}.json', 'w'), indent=1)
    if args.variants:
        write_variant(res, args.out_dir, 'final', w.detach(), (Cf * M).detach(), None if xi is None else xi.detach(), args.sched, clone_or_none(ln), clone_or_none(l0), cfg=clone_or_none(cfg))
        write_variant(res, args.out_dir, 'ema', ema[0], ema[1], ema[2] if xi is not None else None, args.sched, *extra(ema, xi, ln, l0), cfg=ema[-1] if cfg is not None else None)
        for k, c in snap_store.items():
            write_variant(res, args.out_dir, f'it{k}', c[0], c[1], c[2] if xi is not None else None, args.sched, *extra(c, xi, ln, l0), cfg=c[-1] if cfg is not None else None)
    print(f"{name} best_it={best_it}/{it} val {obj} {v0:.6g}->{vbest:.6g} test_mse={test['mse']:.5f} test_mmd={test['mmd']:.5g} "
          f"s/iter={res['s_per_iter']:.2f} peak_GB={res['peak_mem_gb']:.1f} sigmas={[round(s, 4) for s in res['sigmas']]} gpu_min={gpu_min:.1f}", flush=True)
    return res


if __name__ == '__main__':
    main(tyro.cli(Args))
