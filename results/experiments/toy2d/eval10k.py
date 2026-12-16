# Held-out evaluation at larger n (512x4 base nets). No MMD (our sampler trains on it).
#   exact W2 (POT emd, float64) at n=10,000: sampler yeval (noise seeds 101-105) vs true data (seeds 201-205); W2 to the
#     Euler-100 reference from the same noise; floor = true (201-205) vs independent true (301-305), all n=10,000.
#   sliced W2 at n=100,000, 1000 random directions (seed 0): sampler ysl (noise seed 106) vs true (seed 401); floor 401 vs 501.
# Every exact solve is cached in {ds}/w2cache/*.json, so the script is resumable and can run while samplers are still going.
# Usage: python eval10k.py solve DS1,DS2,... [workers]   (waits for missing sampler outputs)
#        python eval10k.py assemble DS1,...               -> {ds}/w2_results.json, {ds}/w2_table.md
import sys, os, json, time, math, numpy as np, torch
NS = [101, 102, 103, 104, 105]; DSD = [201, 202, 203, 204, 205]; FS = [301, 302, 303, 304, 305]; N = 10000; NSL = 100000
rows = {'diffusion': ['euler100', 'ours', 'euler4', 'dpmpp', 'ipndm', 'gits', 'ld3', 'amed', 'gs', 'gas'],
        'flow': ['euler100', 'ours', 'euler4', 'dpmpp', 'ipndm', 'dss', 'bezier']}

def data(ds, n, seed):
    os.environ['DS'] = ds; import core; core.DS = ds; return core.data(n, seed=seed).numpy()

def w2(x, y):
    import ot; C = ot.dist(np.asarray(x, np.float64), np.asarray(y, np.float64)); return float(np.sqrt(ot.emd2([], [], C, numItermax=10**9)))

def sw2(x, y, nproj=1000, seed=0):   # same definition as train_base.sw2
    g = torch.Generator().manual_seed(seed); th = torch.rand(nproj, generator=g) * math.pi
    P = torch.stack([th.cos(), th.sin()], 1).double()
    px = torch.sort(torch.as_tensor(x).double() @ P.T, 0)[0]; py = torch.sort(torch.as_tensor(y).double() @ P.T, 0)[0]
    return float(((px - py) ** 2).mean().sqrt())

def tasks(ds):
    T = [(ds, 'floor', str(d), None) for d in DSD]
    for mdl, ms in rows.items():
        for m in ms:
            for i in range(5):
                T.append((ds, f'{mdl}_{m}', 'data', i))
                if m != 'euler100': T.append((ds, f'{mdl}_{m}', 'ref', i))
    return T

def key(t): return f'{t[0]}/w2cache/{t[1]}_{t[2]}_{t[3]}.json'

def ready(t):
    ds, name = t[0], t[1]
    if name == 'floor': return True
    need = [f'{ds}/out/{name}.pt'] + ([f"{ds}/out/{name.split('_')[0]}_euler100.pt"] if t[2] == 'ref' else [])
    return all(os.path.exists(p) for p in need)

def solve(t):
    ds, name, what, i = t; t0 = time.time()
    if name == 'floor':
        d = int(what); v = w2(data(ds, N, d), data(ds, N, d + 100))
    else:
        y = torch.load(f'{ds}/out/{name}.pt')['yeval'][NS[i]].numpy()
        if what == 'data': other = data(ds, N, DSD[i])
        else: other = torch.load(f"{ds}/out/{name.split('_')[0]}_euler100.pt")['yeval'][NS[i]].numpy()
        assert len(y) == N and len(other) == N
        v = w2(y, other)
    os.makedirs(f'{ds}/w2cache', exist_ok=True); json.dump(dict(w2=v, sec=round(time.time() - t0, 1)), open(key(t), 'w'))
    return t, v

def assemble(ds):
    ms = lambda v: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)), vals=[round(x, 5) for x in v])
    get = lambda t: json.load(open(key(t)))['w2']
    trs = data(ds, NSL, 401)
    res = {'floor': ms([get((ds, 'floor', str(d), None)) for d in DSD]), 'floor_sw2': sw2(trs, data(ds, NSL, 501)),
           'setup': dict(n=N, noise_seeds=NS, data_seeds=DSD, floor_seeds=FS, n_sliced=NSL, sliced_noise_seed=106,
                         sliced_data_seed=401, sliced_floor_seed=501, nproj=1000, std='sample std (ddof=1) over the 5 noise/data sets',
                         w2='exact OT (POT emd, float64) between equal-size empirical measures')}
    for mdl, mm in rows.items():
        res[mdl] = {}; refsl = torch.load(f'{ds}/out/{mdl}_euler100.pt')['ysl'].numpy()
        for m in mm:
            if not os.path.exists(f'{ds}/out/{mdl}_{m}.pt'): res[mdl][m] = dict(failed=True); continue
            ysl = torch.load(f'{ds}/out/{mdl}_{m}.pt')['ysl'].numpy()
            res[mdl][m] = dict(w2_data=ms([get((ds, f'{mdl}_{m}', 'data', i)) for i in range(5)]),
                               w2_ref=ms([0.0] * 5 if m == 'euler100' else [get((ds, f'{mdl}_{m}', 'ref', i)) for i in range(5)]),
                               sw2_data=sw2(ysl, trs), sw2_ref=sw2(ysl, refsl))
    json.dump(res, open(f'{ds}/w2_results.json', 'w'), indent=1); return res

if __name__ == '__main__':
    mode, dss = sys.argv[1], sys.argv[2].split(',')
    if mode == 'solve':
        from multiprocessing import get_context
        nw = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        todo = [t for ds in dss for t in tasks(ds) if not os.path.exists(key(t))]
        print(len(todo), 'solves', flush=True)
        with get_context('spawn').Pool(nw, maxtasksperchild=1) as pool:
            pend = []
            while todo or pend:
                rdy = [t for t in todo if ready(t)]; todo = [t for t in todo if t not in rdy]
                pend += [pool.apply_async(solve, (t,)) for t in rdy]
                done = [p for p in pend if p.ready()]
                for p in done: t, v = p.get(); print(t, round(v, 5), flush=True)
                pend = [p for p in pend if p not in done]
                time.sleep(5)
    else:
        for ds in dss:
            r = assemble(ds); print(ds, 'floor', r['floor']['mean'], 'sw2 floor', r['floor_sw2'])
