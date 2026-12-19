"""Exploratory, after the gate verdict (never used for it): how the Stage 1 excess over the random control depends on the estimator. Per solver group,
MMD gradient, b weights: z of U - U_random with (1) the pre-registered SE (mean of the seeds' SEs), (2) SE / sqrt(3) (seeds independent), (3) the SE over
the 5 pairs of the seed-averaged values, (4) all 45 batch pairs (delete-one-batch jackknife; mean of the seeds' SEs), (5) as 1 per unit state change;
the gradient contrast in the coordinates S2Structured would train; and the per-band weight gradients. Prints; writes explore_gate.json."""
import json

import numpy as np

import collect_diagnostics as cd


def excess_matrix(data, meta, basis):
    """[B, B] batch-pair matrix of U - mean U_random, b weights, MMD."""
    B, n, C = meta["batches"], meta["batch"], meta["shape"][0]
    sel = [p for p, (_, j) in enumerate(meta["pairs"]) if j > 0]
    r = cd.grouped(np.array(meta["cell_ranks"]), basis, C)
    mean = lambda v: v[:, sel].astype(np.float64).reshape(B, n, len(sel), *v.shape[2:]).mean(1)  # noqa: E731
    g = cd.grouped(mean(data["mmd_cells"].reshape(B * n, len(meta["pairs"]), -1)), basis, C) / r ** 0.5
    gr = cd.grouped(mean(data["mmd_random"]), basis, C) / r ** 0.5
    return np.einsum("bpm,cpm->bc", g, g) - np.einsum("bpdm,cpdm->bc", gr, gr) / gr.shape[2]


out = {}
for name in [n for n, v in cd.SOLVERS.items() if v[2] == "mmd" and (cd.E / f"diagnostics/{n}_seed125.json").exists()]:
    for basis in cd.STRUCTURED:
        ms, res = [], []
        for s in cd.SEEDS:
            meta = json.loads((cd.E / f"diagnostics/{name}_seed{s}.json").read_text())
            ms.append(excess_matrix(np.load(cd.E / f"diagnostics/{name}_seed{s}.npz"), meta, basis))
        pairs = np.array([m[range(0, 10, 2), range(1, 10, 2)] for m in ms])
        avg, se = pairs.mean(), (pairs.std(1, ddof=1) / 5 ** 0.5).mean()
        pool = [cd.pooled(m) for m in ms]
        r = dict(registered=avg / se, independent=avg / se * 3 ** 0.5, seed_averaged=avg / (pairs.mean(0).std(ddof=1) / 5 ** 0.5),
                 pooled=np.mean([p["value"] for p in pool]) / np.mean([p["se"] for p in pool]), pooled_seeds=[p["value"] / p["se"] for p in pool])
        out[f"{name} {basis}"] = r
        print(f"{name:22s} {basis:18s} " + "  ".join(f"{k} {v:+.1f}" if np.isscalar(v) else f"{k} {[round(x, 1) for x in v]}" for k, v in r.items()))
(cd.E / "explore_gate.json").write_text(json.dumps(cd.stamp(out), indent=1))
R = json.loads((cd.E / "stage1.json").read_text())["results"]
for name, seeds in R.items():
    for o in [k for k in seeds["123"] if k != "meta"]:
        print(name, "grad", o)
        for b in cd.STRUCTURED:
            t = cd.mean3([seeds[s][o]["b"]["bases"][b]["trainable_contrast"] for s in seeds])
            print(f"   trainable contrast {b:18s} z {cd.z(t):+.1f}  cancellation {np.mean([np.mean(seeds[s][o]['b']['bases'][b]['cancellation']) for s in seeds]):.2f} opposing {[seeds[s][o]['b']['bases'][b]['opposing'] for s in seeds]}")
        f = [np.array(seeds[s][o]["b"]["bases"]["frequency4"]["weight_z"]) for s in seeds]
        for p, pr in enumerate(seeds["123"][o]["b"]["bases"]["frequency4"]["pairs"]):
            print(f"   x{pr[0] + 1}<-v{pr[1] - 1} band z per seed", " | ".join(" ".join(f"{v:+5.1f}" for v in q[p]) for q in f))


def trained_coordinates(name, o, basis, seed):
    """Gradient contrast between projections in S2Structured's free_B, structured and random (mean of draws), per batch pair; and batch-level t of g_ijm."""
    meta = json.loads((cd.E / f"diagnostics/{name}_seed{seed}.json").read_text())
    data, control = np.load(cd.E / f"diagnostics/{name}_seed{seed}.npz"), json.loads(cd.Path(meta["control"]).read_text())
    B, n, C, N = meta["batches"], meta["batch"], meta["shape"][0], meta["nfe"]
    sel = [p for p, (_, j) in enumerate(meta["pairs"]) if j > 0]
    r = cd.grouped(np.array(meta["cell_ranks"]), basis, C)
    mean = lambda v: v[:, sel].astype(np.float64).reshape(B, n, len(sel), *v.shape[2:]).mean(1)  # noqa: E731
    g = cd.grouped(mean(data[f"{o}_cells"].reshape(B * n, len(meta["pairs"]), -1)), basis, C)
    gr = cd.grouped(mean(data[f"{o}_random"]), basis, C)

    def contrast(v):
        W = np.zeros((B, N, N, v.shape[-1]))
        for i, p in enumerate(sel):
            W[:, meta["pairs"][p][0], meta["pairs"][p][1] - 1] = v[:, i]
        h = cd.trainable(meta, W, control)
        return cd.cross(h) - cd.cross(h.sum(1)) / len(r)
    rand = np.mean([contrast(gr[:, :, d]) for d in range(gr.shape[2])], 0)
    return contrast(g), rand, g.mean(0) / (g.std(0, ddof=1) / B ** 0.5), [meta["pairs"][p] for p in sel]


print("\nexploratory: gradient contrast between projections in the trained coordinates (free_B), structured vs random control")
trained = {}
for name, (_, _, _) in cd.SOLVERS.items():
    if not (cd.E / f"diagnostics/{name}_seed125.json").exists():
        continue
    for o in json.loads((cd.E / f"diagnostics/{name}_seed123.json").read_text())["costs"]:
        for basis in cd.STRUCTURED:
            got = [trained_coordinates(name, o, basis, s) for s in cd.SEEDS]
            s, r, x = (cd.mean3([cd.estimate(f(g)) for g in got]) for f in (lambda g: g[0], lambda g: g[1], lambda g: g[0] - g[1]))
            trained[f"{name} {o} {basis}"] = dict(structured=s, random=r, excess=x, batch_t=[g[2].tolist() for g in got], pairs=got[0][3])
            print(f"{name:24s} grad {o} {basis:18s} structured {s['value']:.2e} random {r['value']:.2e} excess z {cd.z(x):+.1f} seeds>0 {min(x['seeds']) > 0}")
        for p, pr in enumerate(got[0][3]):
            f = trained[f"{name} {o} frequency4"]["batch_t"]
            print(f"      x{pr[0] + 1}<-v{pr[1] - 1} batch-level t", " | ".join(" ".join(f"{v:+5.1f}" for v in q[p]) for q in f))
(cd.E / "explore_gate.json").write_text(json.dumps(cd.stamp(dict(excess_z=out, trained_coordinates=trained)), indent=1))
