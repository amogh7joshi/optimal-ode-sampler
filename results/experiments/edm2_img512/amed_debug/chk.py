import sys, torch
sys.path.insert(0, 'edm2_img512/scripts')
import learned_edm2 as L
su, sa, nets = L.load_amed()
den = L.get_den()
k = 32
noise, y = L.pairs(list(range(k)))
com = dict(sigma_min=L.SMIN, sigma_max=L.SMAX, schedule_type='polynomial', schedule_rho=7, predict_x0=True, lower_order_final=True, max_order=3)
with torch.no_grad():
    ref = sa.heun_sampler(den, noise, class_labels=y, num_steps=33, afs=False, **com).float()
    print('heun ref ok', ref.shape, flush=True)
def mse(o): return ((o-ref)**2).mean().item()
class Stub(torch.nn.Module):
    scale_time, scale_dir = 0, 0
    def forward(s, b, tc, tn, class_labels=None): return torch.full((b.shape[0], 1), 0.5, device=b.device)
orig = sa.get_amed_prediction
def spy(*a, **kw):
    r, sd, st = orig(*a, **kw); print('   r %.3f sd %.3f st %.3f' % (r.mean(), sd.mean(), st.mean()), 'tcur', a[1].flatten()[0].item(), 'tnext', a[2].flatten()[0].item()); return r, sd, st
sa.get_amed_prediction = spy
with torch.no_grad():
    for nfe, afs in [(4, False), (5, True), (6, False)]:
        ns = L.amed_steps(nfe, afs)
        print('NFE', nfe, 'ns', ns)
        o = sa.amed_sampler(den, noise, class_labels=y, num_steps=ns, sigma_min=L.SMIN, sigma_max=L.SMAX, afs=False, AMED_predictor=Stub()).float()
        print(' stub r=.5 noafs mse', mse(o))
        for fn in ['euler_sampler', 'heun_sampler']:
            n2 = nfe + 1 if fn == 'euler_sampler' else nfe // 2 + 1
            try: o = getattr(sa, fn)(den, noise, class_labels=y, num_steps=n2, afs=False, **com).float(); print(' ', fn, n2, 'mse', mse(o))
            except Exception as e: print(fn, e)
        ck = torch.load(L.LD / f'amed_A_N{nfe}.pt'); p = L.amed_predictor(nets, ck['num_steps'], ck['afs']); p.load_state_dict(ck['state'])
        o = sa.amed_sampler(den, noise, class_labels=y, num_steps=ck['num_steps'], sigma_min=L.SMIN, sigma_max=L.SMAX, afs=ck['afs'], AMED_predictor=p).float()
        print(' trained A mse', mse(o), 'afs', ck['afs'])
