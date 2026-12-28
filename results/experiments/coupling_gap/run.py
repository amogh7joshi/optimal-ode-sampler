"""Coupling gap Delta = paired MSE - W2^2(Law x_N, Law y) of few-step samplers against their teacher (Directive Q). Evaluation only.

python run.py teacher  --model sit --set 0 --out DIR      teacher latents and DINOv2 features of noise set 0 (scratch, deleted at the end)
python run.py eval     --model sit --nfe 4 --arms mmd_free,paired_free --out DIR [--floor]
python run.py gaussian --o3 O3_RUNS.jsonl --out DIR       the same estimators on the Gaussian setup, where Delta = 0 (CPU)

Repeat r uses noise sets A = 2r and B = 2r + 1 (labels drawn at random with the noise); n = the first n of a set, so sizes are nested within a repeat
and repeats are independent. Distances are full squared norms (not per element), costs in fp32, exact assignment (scipy).
  paired_mse    mean |x(z) - y(z)|^2 on A                              unbiased
  w2sq_indep    OT between x on A and y on B                           biased up, so delta_hat = paired_mse - w2sq_indep is biased down
  w2sq_shared   OT between x on A and y on A                           <= paired_mse by construction; also biased up as an estimate of W2^2.
                If the true coupling were optimal the identity matching would be optimal in every sample (cyclical monotonicity), so
                moved_shared > 0 (points the optimal matching moves) already shows Delta > 0; moved_shared = 0 shows nothing.
  floor_teacher OT between y on A and y on B;  floor_sampler  OT between x on A and x on B (both 0 in the population)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
RESULTS = MAIN / "results/experiments"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
SIZES, REPEATS, COUNT = (1024, 2048, 4096, 8192), 3, 8192
SEEDS = (123, 124, 125)
ARMS = dict(paired_fixed="recipe_v2/controls/{m}_{n}steps_latentmse_s2_fixedendpoint_seed{s}.json",
            paired_free="recipe_v2/controls/{m}_{n}steps_latentmse_s2_freeendpoint_seed{s}.json",
            mmd_fixed="recipe_v2/controls/{m}_{n}steps_mmd_s2_fixedendpoint_seed{s}.json",
            mmd_free="recipe_v2/controls/{m}_{n}steps_mmd_s2_freeendpoint_seed{s}.json",
            final="query_placement/controls/{m}_{n}steps_mmd_fixedafs_firstsum_seed{s}.json",
            base=None)  # base: the untrained Euler / DDIM start of every arm


# ---------------------------------------------------------------- estimators
def cost_matrix(x, y, centre):
    x, y = (x - centre).float(), (y - centre).float()
    return (x.square().sum(1)[:, None] + y.square().sum(1)[None] - 2 * x @ y.T).cpu().numpy()


def match(path, sizes):
    """Exact OT at every size on the leading block of a saved cost matrix; per size (cost, diagonal cost, points moved off the diagonal, CPU seconds)."""
    from scipy.optimize import linear_sum_assignment
    C, out = np.load(path), {}
    os.remove(path)
    for n in sizes:
        t, block = time.process_time(), C[:n, :n]
        i, j = linear_sum_assignment(block)
        out[n] = float(block[i, j].mean(dtype=np.float64)), float(np.diag(block).mean(dtype=np.float64)), float((i != j).mean()), time.process_time() - t
    return out


class Matcher:
    def __init__(self, workers):
        self.pool, self.dir, self.k = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")), Path(os.environ.get("OT_TMP", "/dev/shm")) / f"ot_{os.getpid()}", 0
        self.dir.mkdir(parents=True)

    def __call__(self, x, y, centre):
        self.k += 1
        path = self.dir / f"{self.k}.npy"
        np.save(path, cost_matrix(x, y, centre))
        return self.pool.submit(match, path, SIZES)

    def close(self):
        self.pool.shutdown()
        self.dir.rmdir()


def submit(match, x_a, y_a, x_b, y_b):
    """Paired cost per size and the pending OT problems of one repeat."""
    c = y_a.mean(0)
    pair = (x_a - y_a).double().square().sum(1)
    return dict(paired={n: float(pair[:n].mean()) for n in SIZES}, paired_se={n: float(pair[:n].std() / n ** 0.5) for n in SIZES},
                indep=match(x_a, y_b, c), shared=match(x_a, y_a, c), sampler=match(x_a, x_b, c))


def rows(job, **head):
    r = {k: job[k].result() for k in ("indep", "shared", "sampler")}
    out = []
    for n in SIZES:
        p = job["paired"][n]
        w, (ws, diag, moved, _) = r["indep"][n][0], r["shared"][n]
        shared = p - (diag - ws)  # the gain of the matching over the identity, from one matrix: exactly 0 if nothing moves
        out.append(dict(head, n=n, paired_mse=p, paired_se=job["paired_se"][n], w2sq_indep=w, w2sq_shared=shared, floor_sampler=r["sampler"][n][0],
                        delta_hat=p - w, delta_over_paired=(p - w) / p, shared_gap=diag - ws, moved_shared=moved, ot_cpu_s=r["indep"][n][3]))
    return out


def variance(x):
    return float(x.double().var(0).sum())


# ---------------------------------------------------------------- noise and teacher
def inputs(model, k):
    """Unit noise and labels of set k: seeds no other split uses."""
    if model == "sit":
        from make_teacher_data import make_pairs
        z, y = make_pairs(810000 + k, COUNT)
        return z.cuda(), y.cuda()
    from backbones import seeded_normal
    parts = [seeded_normal(s, (4, 64, 64), classes=1000) for s in (torch.arange(COUNT) + 61000000 + 10000 * k).split(512)]
    return tuple(torch.cat(p) for p in zip(*parts))


@torch.no_grad()
def teacher(model, k, out):
    """The solver behind the paired targets: SiT dopri5 1e-5 (scripts/make_teacher_data.py), EDM2 Heun-64 (edm2_img512/scripts/oc_edm2.py).
    64 stored test targets are solved again first as a check."""
    start, test = time.time(), torch.load(MAIN / "data/training" / model / "test.pt")
    if model == "sit":
        import make_teacher_data as mt
        import backbones
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        bb = backbones.LatentFlow("sit", guidance=1.375)
        solve = lambda z, y: mt.teacher(bb, z, y, 128)[0]  # noqa: E731
        z, y = inputs(model, k)
        again = solve(test["noise"][:128], test["label"][:128])[:64]
    else:
        sys.path.insert(0, str(RESULTS / "edm2_img512/scripts"))
        import oc_edm2 as oc
        net, gnet, _, w = oc.ec.load_nets(oc.PRESET)
        run = lambda s: torch.cat([oc.ec.sample(oc.gi.edm_sampler, net, gnet, b.tolist(), w, num_steps=oc.TEACHER_STEPS)[0].float().cpu() for b in s.split(64)])  # noqa: E731
        again = run(torch.arange(64) + oc.SPLITS["test"][0])
        solve = lambda z, y: run(torch.arange(COUNT) + 61000000 + 10000 * k)  # noqa: E731
        z = y = None
    ref = test["ref"][:64].float().cpu()
    check = float((again - ref).norm() / ref.norm())
    print(f"stored test targets solved again: relative L2 difference {check:.2e}", flush=True)
    assert check < 0.05, check
    t = time.time()
    lat, solve_s = solve(z, y), time.time() - t
    if model == "edm2":
        del net, gnet
        torch.cuda.empty_cache()
        import backbones
    bb = backbones.load(model)
    phi = bb.cost().features(bb, lat.cuda()).cpu()
    assert lat.isfinite().all() and phi.isfinite().all()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(latent=lat, dino=phi, check=check, solve_seconds=solve_s, total_seconds=time.time() - start), out / f"teacher_{model}_{k}.pt")
    print(f"DONE set {k}: solve {solve_s:.0f}s, total {time.time() - start:.0f}s", flush=True)


# ---------------------------------------------------------------- samplers
@torch.no_grad()
def evaluate(model, nfe, arms, out, workers, floor):
    import backbones
    import shooting
    import tableau
    from evaluate import sampler
    from provenance import stamp

    bb, match, t0 = backbones.load(model), Matcher(workers), time.time()
    cost, Z = bb.cost(), [inputs(model, k) for k in range(2 * REPEATS)]
    T = [torch.load(out / f"teacher_{model}_{k}.pt") for k in range(2 * REPEATS)]
    Y = {s: [t[s].cuda().flatten(1) for t in T] for s in ("latent", "dino")}
    dest = out / "runs"
    dest.mkdir(exist_ok=True)
    if floor:
        jobs = [(s, r, match(Y[s][2 * r], Y[s][2 * r + 1], Y[s][2 * r].mean(0))) for s in Y for r in range(REPEATS)]
        res = [dict(space=s, repeat=r, n=n, floor_teacher=v[0]) for s, r, j in jobs for n, v in j.result().items()]
        info = dict(model=model, floors=res, teacher_variance={s: variance(torch.cat(Y[s])) for s in Y}, teacher_check=[t["check"] for t in T],
                    teacher_solve_seconds=[t["solve_seconds"] for t in T], gpu=torch.cuda.get_device_name())
        (dest / f"floor_{model}.json").write_text(json.dumps(stamp(info), indent=1))
    pending = []
    for arm in arms:
        for seed in (SEEDS if ARMS[arm] else (0,)):
            name = f"{model}_{nfe}steps_{arm}_seed{seed}"
            if (dest / f"{name}.json").exists():
                continue
            if ARMS[arm]:
                control = RESULTS / ARMS[arm].format(m=model, n=nfe, s=seed)
                saved = json.loads(control.read_text())
                assert (saved["model"], saved["nfe"], saved["seed"]) == (model, nfe, seed), control
                fn, calls = sampler(bb, str(control), None, None)
                assert calls == nfe, (calls, nfe)
            else:
                control = None
                a, B = (torch.tensor(v, dtype=torch.float32, device="cuda") for v in tableau.ddim(bb.grid(nfe)))
                fn = lambda z, y, a=a, B=B: shooting.generate(bb, a, B, z, y)  # noqa: E731
            torch.cuda.synchronize()
            t = time.time()
            x = [torch.cat([fn(z, y) for z, y in zip(zs.split(bb.sample_batch), ys.split(bb.sample_batch))]).float() for zs, ys in Z]
            torch.cuda.synchronize()
            sample_s, t = (time.time() - t) / len(Z), time.time()
            X = dict(latent=[v.flatten(1) for v in x], dino=[cost.features(bb, v) for v in x])
            torch.cuda.synchronize()
            feat_s, t = (time.time() - t) / len(Z), time.time()
            assert all(v.isfinite().all() for s in X for v in X[s])
            jobs = [(s, r, submit(match, X[s][2 * r], Y[s][2 * r], X[s][2 * r + 1], Y[s][2 * r + 1])) for s in X for r in range(REPEATS)]
            info = dict(model=model, nfe=nfe, arm=arm, seed=seed, control=str(control.relative_to(MAIN)) if control else None, gpu=torch.cuda.get_device_name(),
                        sample_gpu_s_per_8192=sample_s, dino_gpu_s_per_8192=feat_s, cost_matrix_s=(time.time() - t) / len(jobs) / 3,
                        sampler_variance={s: variance(torch.cat(X[s])) for s in X}, dim={s: X[s][0].shape[1] for s in X},
                        paired_all={s: float(np.mean([float((p - q).double().square().sum(1).mean()) for p, q in zip(X[s], Y[s])])) for s in X})
            pending.append((name, info, jobs))
            print(f"{name}: sampled {sample_s:.0f}s, features {feat_s:.0f}s per 8192; paired latent per element {info['paired_all']['latent'] / info['dim']['latent']:.4f}; {time.time() - t0:.0f}s", flush=True)
            while len(pending) > 1:  # keep at most one checkpoint's matchings queued behind the current one
                write(dest, *pending.pop(0), stamp)
    for p in pending:
        write(dest, *p, stamp)
    match.close()
    print("DONE", f"{time.time() - t0:.0f}s, max GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


def write(dest, name, info, jobs, stamp):
    res = [q for s, r, j in jobs for q in rows(j, space=s, repeat=r)]
    (dest / f"{name}.json").write_text(json.dumps(stamp(dict(info, rows=res)), indent=1))


# ---------------------------------------------------------------- Gaussian check
def gaussian(o3, out, workers):
    """Solvers of Directive O3 (d = 64, teacher target): sample and teacher endpoint are mu + dm + g z and mu + shift + T z, in the eigenbasis.
    Delta = 4 sum_{g_i T_i < 0} |g_i T_i| (Directive O4), 0 for these solvers. flipped: the same solver with the gain of its 8 widest directions
    negated, a positive control with a known Delta > 0."""
    sys.path.insert(0, str(MAIN / ".claude/worktrees/directive-o-toy/toy/ensemble_and_prices"))
    from gauss_predictions import Target
    from provenance import stamp
    best = {}
    for line in open(o3):
        r = json.loads(line)
        if r["target"] == "teacher" and r["cost_name"] in ("paired", "mmd") and r["space"] in ("base", "endpoint") and r["nfe"] in (2, 4):
            k = (r["cost_name"], r["space"], r["nfe"])
            if k not in best or r["cost"] < best[k]["cost"]:
                best[k] = r
    match, pending, floors = Matcher(workers), [], []
    draw = lambda r, side: torch.randn(COUNT, 64, generator=torch.Generator().manual_seed(9100 + 2 * r + side), dtype=torch.float64)  # noqa: E731
    Z = [(draw(r, 0), draw(r, 1)) for r in range(REPEATS)]
    for i, ((cost, space, nfe), rec) in enumerate(sorted(best.items())):
        P = Target(64, "paired", nfe, space, "teacher")
        dm, g = P.moments(torch.tensor(rec["theta"]))
        T, mean = P.var.sqrt(), P.shift
        for flip in (False, True) if nfe == 4 else (False,):
            h = g.clone()
            if flip:
                h[P.lam.argsort(descending=True)[:8]] *= -1
            true_w2 = float((dm - mean).square().sum() + (h.abs() - T).square().sum())
            true_paired = float((dm - mean).square().sum() + (h - T).square().sum())
            f = lambda z: ((dm + h * z).float(), (mean + T * z).float())  # noqa: E731
            head = dict(cost=cost, endpoint="fixed" if space == "base" else "free", nfe=nfe, flipped=flip, true_paired=true_paired, true_w2sq=true_w2,
                        true_delta=true_paired - true_w2, teacher_variance=float((T ** 2).sum()))
            for r, (za, zb) in enumerate(Z):
                (xa, ya), (xb, yb) = f(za), f(zb)
                pending.append((dict(head, repeat=r), submit(match, xa, ya, xb, yb)))
                if i == 0 and not flip:
                    floors.append(match(ya, yb, ya.mean(0)))
    floor = [f.result() for f in floors]
    res = [dict(q, floor_teacher=floor[q["repeat"]][q["n"]][0]) for h, j in pending for q in rows(j, **h)]
    match.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "gaussian.json").write_text(json.dumps(stamp(dict(rows=res)), indent=1))
    print("DONE", len(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("teacher", "eval", "gaussian"))
    ap.add_argument("--model", choices=("sit", "edm2"))
    ap.add_argument("--set", type=int)
    ap.add_argument("--nfe", type=int)
    ap.add_argument("--arms", help="comma-separated: " + ", ".join(ARMS))
    ap.add_argument("--floor", action="store_true", help="also the teacher-vs-teacher floors of this model")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--o3")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.mode == "teacher":
        teacher(a.model, a.set, a.out)
    elif a.mode == "eval":
        evaluate(a.model, a.nfe, a.arms.split(","), a.out, a.workers, a.floor)
    else:
        gaussian(a.o3, a.out, a.workers)
