"""EDM2-S learned-solver competitors (DSS, LD3, AMED): official code ported at the guided-denoiser interface; train, verify, eval shards."""
import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402
import solvers_edm2 as se  # noqa: E402

X = ec.X
LD = X / 'learned'
B2 = X.parent / 'edm_cifar' / 'vendor' / 'b2'
LD3D = B2 / 'LD3'
AMD = B2 / 'diff-sampler' / 'amed-solver-main'
NSD = X.parent / 'flowdcn' / 'vendor' / 'NeuralSolver' / 'src' / 'diffusion'
sys.path.insert(0, str(X.parent / 'flowdcn' / 'vendor' / 'pylib'))
SMIN, SMAX, RHO = se.SIGMA_MIN, se.SIGMA_MAX, 7
DEV = 'cuda'
SHAPE = (4, 64, 64)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def get_den():
    net, gnet, enc, g = ec.load_nets(se.PRESET, DEV)
    for m in (net, gnet):
        m.requires_grad_(False)
    den = se.GuidedDenoiser(net, gnet, g)
    den.img_resolution, den.img_channels = 64, 4
    den.model = types.SimpleNamespace(enc=net.unet.enc)
    return den


def pairs(seeds, labels=None, device=DEV):
    """Noise (unscaled) and one-hot labels exactly as ec.sample builds them; stored labels override the drawn ones."""
    rnd = ec.gi.StackedRandomGenerator(device, seeds)
    noise = rnd.randn([len(seeds), *SHAPE], device=device)
    drawn = rnd.randint(1000, size=[len(seeds)], device=device)
    y = drawn if labels is None else torch.as_tensor(labels, device=device)
    return noise, torch.eye(1000, device=device)[y]


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def write_meta(name, **kw):
    LD.mkdir(exist_ok=True)
    (LD / f'{name}.meta.json').write_text(json.dumps(kw))


# ---------------- LD3 ----------------
def ld3_imports():
    try:
        import lpips  # noqa: F401
    except ImportError:
        sys.modules['lpips'] = types.ModuleType('lpips')
    fns = se.load_fn(LD3D / 'utils.py', ['move_tensor_to_device', 'compute_distance_between_two', 'compute_distance_between_two_L1'])
    stub = types.ModuleType('utils')
    for f in fns:
        setattr(stub, f.__name__, f)
    sys.modules['utils'] = stub
    sys.path.append(str(LD3D))
    ld3_dataset = load_mod('dataset', LD3D / 'dataset.py')
    import trainer as tr
    LD3Dataset = ld3_dataset.LD3Dataset
    from noise_schedulers import NoiseScheduleVE
    from samplers.uni_pc import UniPC
    tr.save_gif = lambda p: None
    tr.LD3Trainer._visual_times = lambda self: None
    return tr, LD3Dataset, NoiseScheduleVE, UniPC


def ld3_model(den, ns):
    def fn(x, t, cond=None, uncond=None):
        d = den(x.float(), t.float(), cond).to(torch.float64)
        return (x - ns.marginal_alpha(t)[:, None, None, None] * d) / ns.marginal_std(t)[:, None, None, None]
    return fn


class StopTraining(Exception):
    pass


def ld3_train(budget, n, cap_s):
    tr, ds_cls, NSVE, UniPC = ld3_imports()
    den = get_den()
    ns = NSVE(schedule='edm')
    solver = UniPC(ns, variant='bh2')
    ntr = 50 if budget == 'A' else 100
    cal = torch.load(X / 'refs_ours' / 'calib.pt', weights_only=False)
    val = torch.load(X / 'refs_ours' / 'val.pt', weights_only=False)

    def make(d, k):
        noise, y = pairs(d['seeds'][:k], d['labels'][:k])
        return ds_cls([noise[i].cpu() for i in range(k)], [noise[i].cpu() for i in range(k)], [d['ref'][i] for i in range(k)],
                      [y[i].cpu() for i in range(k)], [None] * k)

    out = LD / f'ld3_{budget}_N{n}'
    cfg = tr.TrainingConfig(train_data=make(cal, ntr), valid_data=make(val, ntr), train_batch_size=2, valid_batch_size=25, lr_time_1=0.005,
                            lr_time_2=round(0.1 / n, 8), shift_lr=3.0 * 4 / n, min_lr_time_1=5e-5, min_lr_time_2=1e-6, win_rate=0.5, patient=5,
                            lr_time_decay=0.8, momentum_time_1=0.9, weight_decay_time_1=0.0, loss_type='L2', visualize=False, no_v1=False)
    mc = tr.ModelConfig(net=ld3_model(den, ns), decoding_fn=lambda x: x, noise_schedule=ns, solver=solver, solver_name='uni_pc', order=3, steps=n,
                        prior_bound=round(0.001 * 64 * 64 * 4 / n ** 2, 8), resolution=64, channels=4, time_mode='lambda', solver_extra_params={},
                        snapshot_path=str(out), device=torch.device(DEV))
    t0 = time.time()
    orig = tr.LD3Trainer._examine_checkpoint

    def timed(self, it):
        orig(self, it)
        if time.time() - t0 > cap_s:
            raise StopTraining

    tr.LD3Trainer._examine_checkpoint = timed
    trainer = tr.LD3Trainer(mc, cfg)
    try:
        trainer.train(2, 3)
        stop = 'finished'
    except StopTraining:
        stop = 'time cap'
    el = time.time() - t0
    print(f'ld3 {budget} N{n}: {stop} iters {trainer.cur_iter} best_val {trainer.best_loss:.5f} {el:.0f}s', flush=True)
    write_meta(f'ld3_{budget}_N{n}', gpu_min=el / 60, iters=trainer.cur_iter, n_train=ntr, n_valid=ntr, stop=stop, params=2 * (n + 1),
               teacher='Heun-64 guided, refs_ours calib/val', loss='L2 on latents (no LPIPS: VAE decode at 512)', solver='uni_pc bh2 order 3, lambda time_mode')


def ld3_zero(n, k=16):
    """Untrained LD3 student (uniform logSNR) vs the diff-sampler unipc3_logsnr hook on the same seeds."""
    tr, ds_cls, NSVE, UniPC = ld3_imports()
    den = get_den()
    ns = NSVE(schedule='edm')
    solver = UniPC(ns, variant='bh2')
    t1, t2 = tr.discretize_model_wrapper(torch.ones(n + 1, device=DEV), torch.zeros(n + 1, device=DEV), ns.lambda_max, ns.lambda_min, ns, 'lambda', 0.5)()
    noise, y = pairs(list(range(k)))
    with torch.no_grad():
        x = solver.sample_simple(model_fn=ld3_model(den, ns), x=ns.prior_transformation(noise), timesteps=t1, timesteps2=t2, order=3, NFEs=n,
                                 condition=y, unconditional_condition=None).float()
        ref = se.make_hook('unipc3_logsnr', n)(den.net, noise, y, den.gnet, den.guidance, None)
    return rel(x, ref)


def ld3_hook(n, budget):
    ns = ld3_imports()[2](schedule='edm')
    solver = ld3_imports()[3](ns, variant='bh2')
    ts = torch.load(LD / f'ld3_{budget}_N{n}' / 'best_v2.pt')['best_t_steps'].to(DEV)
    t1, t2 = ts[:n + 1], ts[n + 1:]

    def hook(net, noise, labels, gnet, guidance, randn_like):
        den = se.GuidedDenoiser(net, gnet, guidance)
        with torch.no_grad():
            return solver.sample_simple(model_fn=ld3_model(den, ns), x=ns.prior_transformation(noise), timesteps=t1, timesteps2=t2, order=3, NFEs=n,
                                        condition=labels, unconditional_condition=None).float()
    return hook


# ---------------- DSS ----------------
def sigma_of_u(u):
    a, b = SMIN ** (1 / RHO), SMAX ** (1 / RHO)
    return (a + u * (b - a)) ** RHO


def load_dss_official():
    for nm, rel_p in [('guidance', 'base/guidance.py'), ('scheduling', 'base/scheduling.py'), ('sampling', 'base/sampling.py')]:
        load_mod(f'src.diffusion.base.{nm}', NSD / rel_p)
    return load_mod('src.diffusion.solver_training', NSD / 'solver_training.py')


class DSSSource(torch.nn.Module):
    """Official NeuralSolverSampler (ddpm/neuralsolver.py) parameters and update, on the EDM sigma axis (alpha=1, lambda=1/sigma, rho-7 time map)."""

    def __init__(self, n, softmax_dt=False):
        super().__init__()
        self.num_steps = n
        self.softmax_dt = softmax_dt
        self._raw_solver_coeffs = torch.nn.Parameter(torch.eye(n) * 0)
        self._raw_timedeltas = torch.nn.Parameter(torch.ones(n) if softmax_dt else torch.full((n,), fill_value=1 / n))
        self.guidance = 1.0

    def step_deltas(self):
        return torch.softmax(self._raw_timedeltas, dim=0) if self.softmax_dt else self._raw_timedeltas

    def _timesteps(self):
        t = torch.softmax(self._raw_timedeltas, dim=0)
        return torch.cumsum(t, dim=0)

    def forward(self, net, x, labels, return_x_trajectory=False):
        n = self.num_steps
        u = torch.ones((), device=x.device)
        preds, trajs = [], [x]
        dts = self.step_deltas()
        for i in range(n):
            u_next = (u - dts[i]).clamp(min=0)
            sig, sig_next = sigma_of_u(u), sigma_of_u(u_next)
            x0 = net(x, sig.expand(x.shape[0]), labels)
            preds.append(x0)
            mix, used = 0.0, 0.0
            for j in range(i):
                if n <= 6 and i >= n - 2 and j != i - 1:
                    continue
                mix = mix + self._raw_solver_coeffs[i, j] * preds[j]
                used = used + self._raw_solver_coeffs[i, j]
            mix = mix + (1 - used) * x0
            x = (sig_next / sig) * x + (1 - sig_next / sig) * mix
            u = u_next
            trajs.append(x)
        return trajs if return_x_trajectory else trajs[-1]


class CachedTeacher:
    """Official teacher is DDIM-100; it is run once per iteration and shared by the students trained on the same batch."""

    def __init__(self):
        self.guidance, self.cache = 1.0, None

    def __call__(self, net, images, labels, return_x_trajectory=False):
        return self.cache


@torch.no_grad()
def dss_teacher(den, x, y, steps=100):
    sig = sigma_of_u(torch.linspace(1, 0, steps + 1, device=x.device, dtype=torch.float64)).float()
    trajs = [x]
    for k in range(steps):
        d = (x - den(x, sig[k].expand(x.shape[0]), y)) / sig[k]
        x = x + (sig[k + 1] - sig[k]) * d
        trajs.append(x)
    return trajs


def dss_export(src):
    n = src.num_steps
    dt = src.step_deltas().detach().cpu().double().numpy()
    C = np.tril(src._raw_solver_coeffs.detach().cpu().double().numpy(), -1)
    if n <= 6:
        for i in (n - 2, n - 1):
            for j in range(i - 1):
                C[i, j] = 0.0
    return dt, C


@torch.no_grad()
def dss_converted(den, noise, labels, dt, C):
    """Sampler driven only by the exported control (raw dt, coefficient matrix), same float32 arithmetic as the official forward."""
    n = len(dt)
    dts = torch.as_tensor(dt, device=noise.device, dtype=torch.float32)
    x = noise * SMAX
    u = torch.ones((), device=x.device)
    preds = []
    for i in range(n):
        u_next = (u - dts[i]).clamp(min=0)
        sig, sig_next = sigma_of_u(u), sigma_of_u(u_next)
        x0 = den(x, sig.expand(x.shape[0]), labels)
        preds.append(x0)
        mix, used = 0.0, 0.0
        for j in range(i):
            mix = mix + float(C[i, j]) * preds[j]
            used = used + float(C[i, j])
        mix = mix + (1 - used) * x0
        x = (sig_next / sig) * x + (1 - sig_next / sig) * mix
        u = u_next
    return x


def dss_verify(den, src, k=16):
    noise, y = pairs(list(range(k)))
    dt, C = dss_export(src)
    with torch.no_grad():
        off = src(lambda x, s, yy: den(x, s, yy), noise * SMAX, y)
    conv = dss_converted(den, noise, y, dt, C)
    return rel(conv, off)


def dss_train(ns_list, budget, iters, time_s, state_path, bs=16, lr=1e-2, softmax_dt=False, tag='dss'):
    from lion_pytorch import Lion
    strain = load_dss_official()
    den = get_den()
    teacher = CachedTeacher()
    srcs = {n: DSSSource(n, softmax_dt).to(DEV) for n in ns_list}
    trainers = {}
    opts = {n: Lion(srcs[n].parameters(), lr=lr, weight_decay=0.0) for n in ns_list}
    for n in ns_list:
        t = strain.TrajsReWeightTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
        t.setup(teacher, srcs[n])
        trainers[n] = t
    it, spent = 0, 0.0
    if Path(state_path).exists():
        st = torch.load(state_path, weights_only=False)
        it, spent = st['iters'], st['gpu_s']
        for n in ns_list:
            srcs[n].load_state_dict(st['src'][n])
            opts[n].load_state_dict(st['opt'][n])
    g = torch.Generator(device=DEV).manual_seed(1234 + it)
    t0 = time.time()
    t_tea = 0.0
    while it < iters and time.time() - t0 < time_s:
        x = torch.randn(bs, *SHAPE, device=DEV, generator=g) * SMAX
        y = torch.eye(1000, device=DEV)[torch.randint(1000, (bs,), device=DEV, generator=g)]
        a = time.time()
        teacher.cache = dss_teacher(den, x, y)
        torch.cuda.synchronize()
        t_tea += time.time() - a
        for n in ns_list:
            loss = trainers[n]([lambda xx, s, yy: den(xx, s, yy)], x, y)['loss']
            opts[n].zero_grad()
            loss.backward()
            opts[n].step()
        it += 1
        if it % 50 == 0 or it <= 3:
            print(f'dss {budget} it {it} loss {loss.item():.5f} elapsed {time.time() - t0:.0f}s teacher {t_tea:.0f}s', flush=True)
    spent += time.time() - t0
    torch.save({'iters': it, 'gpu_s': spent, 'src': {n: srcs[n].state_dict() for n in ns_list}, 'opt': {n: opts[n].state_dict() for n in ns_list}}, state_path)
    for n in ns_list:
        dt, C = dss_export(srcs[n])
        err = dss_verify(den, srcs[n])
        print(f'dss N{n}: iters {it} converted-vs-official rel L2 {err:.3e}', flush=True)
        (LD / f'{tag}_{budget}_N{n}.json').write_text(json.dumps({'dt': dt.tolist(), 'C': C.tolist(), 'iters': it, 'verify_rel_l2': err}))
        write_meta(f'{tag}_{budget}_N{n}', softmax_dt=softmax_dt, gpu_min=spent / 60 / (len(ns_list) if budget == 'A' else 1), gpu_min_shared_total=spent / 60, iters=it, batch=bs,
                   params=n * (n + 1) // 2 + n, teacher='DDIM(Euler)-100 guided online, shared across N' if budget == 'A' else 'DDIM(Euler)-100 guided online',
                   verify_rel_l2=err, optimizer=f'Lion lr {lr}', loss='TrajsReWeightTrainer')
    return srcs, den


def dss_zero(n, den, k=16):
    src = DSSSource(n).to(DEV)
    noise, y = pairs(list(range(k)))
    with torch.no_grad():
        off = src(lambda x, s, yy: den(x, s, yy), noise * SMAX, y)
        ref = se.make_hook('euler_poly7', n)(den.net, noise, y, den.gnet, den.guidance, None)
    return rel(off, ref)


def dss_hook(n, budget, tag='dss'):
    c = json.load(open(LD / f'{tag}_{budget}_N{n}.json'))
    dt, C = np.array(c['dt']), np.array(c['C'])

    def hook(net, noise, labels, gnet, guidance, randn_like):
        return dss_converted(se.GuidedDenoiser(net, gnet, guidance), noise, labels, dt, C)
    return hook


# ---------------- AMED ----------------
def load_amed():
    old = sys.modules.get('solver_utils')
    su = load_mod('solver_utils', AMD / 'solver_utils.py')
    sa = load_mod('amed_solvers', AMD / 'solvers_amed.py')
    sys.modules['solver_utils'] = old
    nets = load_mod('amed_networks', AMD / 'training' / 'networks.py')
    return su, sa, nets


def amed_predictor(nets, num_steps, afs):
    p = nets.AMED_predictor(num_steps=num_steps, sampler_stu='amed', sampler_tea='heun', M=1, afs=afs, scale_dir=0.01, scale_time=0, max_order=3,
                            schedule_type='polynomial', schedule_rho=RHO, img_resolution=64, dataset_name='edm2_img512').to(DEV)
    fwd = p.forward
    p.forward = lambda b, *a, **k: fwd(b.float(), *a, **k)
    return p


def amed_steps(nfe, afs):
    return (nfe + (1 if afs else 0)) // 2 + 1


def amed_train(budget, nfe, afs, cap_s, kimg, bs=64, micro=32, lr=5e-3, teacher_steps=32):
    su, sa, nets = load_amed()
    den = get_den()
    ns_ = amed_steps(nfe, afs)
    pred = amed_predictor(nets, ns_, afs)
    opt = torch.optim.Adam(pred.parameters(), lr=lr, betas=[0.9, 0.999], eps=1e-8)
    t_steps = su.get_schedule(ns_, SMIN, SMAX, device=DEV, schedule_type='polynomial', schedule_rho=RHO, net=den)
    sub = max(1, round(teacher_steps / (ns_ - 1)))
    tea_n = sub * (ns_ - 1) + 1
    tea_slice = [i * sub for i in range(1, ns_)]
    common = dict(sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial', schedule_rho=RHO, predict_x0=True, lower_order_final=True, max_order=3)
    g = torch.Generator(device=DEV).manual_seed(4321)
    t0, seen, tick = time.time(), 0, 0
    while seen < kimg * 1000 and time.time() - t0 < cap_s:
        chunks = []
        for _ in range(bs // micro):
            noise = torch.randn(micro, *SHAPE, device=DEV, generator=g)
            y = torch.eye(1000, device=DEV)[torch.randint(1000, (micro,), device=DEV, generator=g)]
            with torch.no_grad():
                traj = sa.heun_sampler(den, noise, class_labels=y, num_steps=tea_n, afs=False, denoise_to_zero=False, return_inters=True,
                                       AMED_predictor=None, train=False, **common)[tea_slice]
            chunks.append([noise * SMAX, y, traj])
        for si in range(ns_ - 1):
            opt.zero_grad(set_to_none=True)
            tc, tn = t_steps[[si]], t_steps[[si + 1]]
            tot = 0.0
            for c in chunks:
                out = sa.amed_sampler(den, c[0] / tc, class_labels=c[1], num_steps=2, sigma_min=tn, sigma_max=tc, afs=afs, denoise_to_zero=False,
                                      return_inters=False, AMED_predictor=pred, step_idx=torch.tensor([si]).reshape(1,), train=True,
                                      **{k: v for k, v in common.items() if k not in ('sigma_min', 'sigma_max')})[0]
                loss = ((out - c[2][si]) ** 2).sum() / bs
                loss.backward()
                tot += loss.item()
                c[0] = c[2][si]
            opt.step()
        seen += bs
        tick += 1
        if tick % 20 == 0 or tick <= 2:
            print(f'amed {budget} nfe {nfe} traj {seen} loss {tot:.4f} elapsed {time.time() - t0:.0f}s', flush=True)
    el = time.time() - t0
    torch.save({'state': pred.state_dict(), 'num_steps': ns_, 'afs': afs}, LD / f'amed2_{budget}_N{nfe}.pt')
    write_meta(f'amed2_{budget}_N{nfe}', gpu_min=el / 60, trajectories=seen, batch=bs, params=sum(p.numel() for p in pred.parameters()), afs=afs,
               num_steps=ns_, teacher=f'Heun {tea_n - 1} steps guided online (on-the-fly), M={sub - 1}', optimizer=f'Adam lr {lr}', nfe_rule='2(num_steps-1)-afs')
    print(f'amed2 {budget} nfe {nfe}: {seen} traj {el:.0f}s', flush=True)
    return pred


def amed_stub_check(nfe=5, k=16):
    """AMED sampler with a fixed predictor (r=0.5, unit scales, no AFS) vs an inline geometric-midpoint solver on the same grid."""
    su, sa, nets = load_amed()
    den = get_den()
    ns_ = nfe // 2 + 1
    ns_ = (nfe // 2) + 1

    class Stub(torch.nn.Module):
        scale_time, scale_dir = 0, 0

        def forward(self, b, tc, tn, class_labels=None):
            return torch.full((b.shape[0], 1), 0.5, device=b.device)

    noise, y = pairs(list(range(k)))
    with torch.no_grad():
        off = sa.amed_sampler(den, noise, class_labels=y, num_steps=ns_, sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial', schedule_rho=RHO,
                              afs=False, AMED_predictor=Stub()).float()
        t = su.get_schedule(ns_, SMIN, SMAX, device=DEV, schedule_type='polynomial', schedule_rho=RHO, net=den)
        x = noise * t[0]
        for i in range(ns_ - 1):
            d = (x - den(x, t[i].expand(k), y)) / t[i]
            tm = (t[i + 1] * t[i]).sqrt()
            xm = x + (tm - t[i]) * d
            dm = (xm - den(xm, tm.expand(k), y)) / tm
            x = x + (t[i + 1] - t[i]) * dm
    return rel(off, x)


def amed_hook(budget, nfe):
    su, sa, nets = load_amed()
    ck = torch.load(LD / f'amed2_{budget}_N{nfe}.pt')
    pred = amed_predictor(nets, ck['num_steps'], ck['afs'])
    pred.load_state_dict(ck['state'])

    def hook(net, noise, labels, gnet, guidance, randn_like):
        den = se.GuidedDenoiser(net, gnet, guidance)
        den.img_resolution, den.img_channels, den.model = 64, 4, types.SimpleNamespace(enc=net.unet.enc)
        with torch.no_grad():
            return sa.amed_sampler(den, noise, class_labels=labels, num_steps=ck['num_steps'], sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial',
                                   schedule_rho=RHO, afs=ck['afs'], AMED_predictor=pred).float()
    return hook


# ---------------- eval ----------------
def get_hook(method, budget, nfe):
    return {'ld3': lambda: ld3_hook(nfe, budget), 'dss': lambda: dss_hook(nfe, budget), 'dssfix': lambda: dss_hook(nfe, budget, 'dssfix'), 'amed2': lambda: amed_hook(budget, nfe)}[method]()


def shard(method, budget, nfe, sh, nsh, out):
    hook = get_hook(method, budget, nfe)
    se.make_hook = lambda arm, n: hook
    se.run_shard('x', nfe, sh, nsh, 50000, out)


def merge(method, budget, nfe, feats):
    stats = ec.merge_shards(feats)
    res = ec.metrics(stats)
    name = f'{method}_{budget}_N{nfe}'
    meta = json.load(open(LD / f'{name}.meta.json'))
    sched = {'ld3': 'learned timesteps (uni_pc bh2)', 'dss': 'learned timedeltas+coeffs', 'dssfix': 'learned softmax timedeltas+coeffs', 'amed2': 'edm rho7 + learned r'}[method]
    row = {'method': name, 'nfe': nfe, 'fid': res['fid'], 'fd_dinov2': res['fd_dinov2'], 'n': stats['num_images'], 'seeds': '0-49999', 'schedule': sched,
           'source': 'official code, EDM2 port', 'preset': se.PRESET, 'notes': json.dumps(meta)}
    with open(X / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row))


def smoke():
    LD.mkdir(exist_ok=True)
    den = get_den()
    for n in (3, 5):
        print(f'ld3 zero-training vs unipc3_logsnr N{n}: rel L2 {ld3_zero(n):.3e}', flush=True)
    for n in (3, 5):
        print(f'dss zero-training vs euler_poly7 N{n}: rel L2 {dss_zero(n, den):.3e}', flush=True)
    print(f'amed stub (r=0.5) vs inline midpoint nfe5: rel L2 {amed_stub_check():.3e}', flush=True)
    t = time.time()
    dss_train([4], 'S', 6, 600, str(LD / 'smoke_dss_state.pt'))
    print(f'dss smoke 6 iters bs4 N4: {time.time() - t:.0f}s incl load', flush=True)
    t = time.time()
    ld3_train('A', 4, 60)
    print(f'ld3 smoke: {time.time() - t:.0f}s incl load', flush=True)
    t = time.time()
    amed_train('S', 5, True, 60, 1)
    print(f'amed smoke: {time.time() - t:.0f}s incl load', flush=True)
    hook = amed_hook('S', 5)
    net, gnet, enc, g = ec.load_nets(se.PRESET, DEV)
    noise, y = pairs(list(range(4)))
    print('amed eval hook ok', tuple(hook(net, noise, y, gnet, g, None).shape), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['smoke', 'ld3', 'dss', 'amed', 'shard', 'merge'])
    p.add_argument('--dt-param', choices=['raw', 'softmax'], default='raw')
    p.add_argument('--method')
    p.add_argument('--budget')
    p.add_argument('--nfe', type=int)
    p.add_argument('--ns', type=int, nargs='+')
    p.add_argument('--afs', type=int, default=1)
    p.add_argument('--cap-s', type=float, default=1e9)
    p.add_argument('--iters', type=int, default=12500)
    p.add_argument('--kimg', type=float, default=10)
    p.add_argument('--state')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=2)
    p.add_argument('--out')
    p.add_argument('--feats', nargs='+')
    a = p.parse_args()
    LD.mkdir(exist_ok=True)
    if a.cmd == 'smoke':
        smoke()
    elif a.cmd == 'ld3':
        ld3_train(a.budget, a.nfe, a.cap_s)
    elif a.cmd == 'dss':
        dss_train(a.ns, a.budget, a.iters, a.cap_s, a.state, softmax_dt=a.dt_param == 'softmax', tag='dssfix' if a.dt_param == 'softmax' else 'dss')
    elif a.cmd == 'amed':
        amed_train(a.budget, a.nfe, bool(a.afs), a.cap_s, a.kimg)
    elif a.cmd == 'shard':
        shard(a.method, a.budget, a.nfe, a.shard, a.nshards, a.out)
    else:
        merge(a.method, a.budget, a.nfe, a.feats)


if __name__ == '__main__':
    main()
