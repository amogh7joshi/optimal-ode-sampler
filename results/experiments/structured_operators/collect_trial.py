"""Stage 2 readout of Directive O (CPU): S2 with one weight copy per frequency band against the matched S2 runs of converged_reruns, SiT NFE 4
and 6, seeds 123-125; rules: predictions.md (Stage 2). Writes tracker/op_trial.csv, trial.json and trial_weights.png (learned velocity weights
per band and step, minus the matched S2 run's scalar weight)."""
import csv
import json
import statistics as st

import matplotlib
import numpy as np

import collect_diagnostics as cd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASIS, SEEDS = "frequency4", cd.SEEDS
REF = cd.E.parent / "converged_reruns"
HIGHER = dict(fid50k=False, inception_score=True, clip_top1=True, clip_top5=True, precision=True, recall=True, heldout_mmd=False, fd_dinov2=False)
read = lambda p: json.loads(p.read_text())  # noqa: E731


def run(nfe: int, arm: str, seed: int) -> tuple[dict, np.ndarray, list]:
    name = f"sit_{nfe}steps_mmd_{arm}_seed{seed}"
    home = cd.E if arm == BASIS else REF
    c, f, h = read(home / f"controls/{name}.json"), read(cd.E / f"scores/{name}_50k.json"), read(home / f"heldout/{name}.json")
    assert c["steps"] == 1500 and c["batch"] == 32 and f["n"] == 50000, name
    if arm != BASIS:  # the rescoring reproduces the stored FID
        assert abs(f["fid"] - read(REF / f"scores/{name}_50k.json")["fid"]) < 0.02, name
    row = dict(nfe=nfe, arm=arm, seed=seed, fid50k=f["fid"], heldout_mmd=h["heldout_mmd"], **{k: f[k] for k in HIGHER if k in f},
               train_gpu_s=c["timing"]["train_gpu_seconds"], gpu=c["timing"]["gpu"], processes_on_gpu=c["timing"]["processes_on_gpu"],
               learned_parameters=c.get("parameter_count", nfe + nfe * (nfe - 1) // 2), val_cost=c["val_cost"])
    return row, np.array(c["velocity_form"]["W"]), c["velocity_form"]["t"]


if __name__ == "__main__":
    rows, cells, weights = [], {}, {}
    for n in (4, 6):
        for arm in ("s2_freeendpoint", BASIS):
            got = [run(n, arm, s) for s in SEEDS]
            weights[n, arm] = [(g[1], g[2]) for g in got]
            g = [x[0] for x in got]
            med = st.median(x["fid50k"] for x in g)
            for x in g:
                x["blow_up"] = "yes" if x["fid50k"] > 1.5 * med else ""
            m = dict(nfe=n, arm=arm, seed="mean", learned_parameters=g[0]["learned_parameters"], blow_up=sum(x["blow_up"] == "yes" for x in g) or "")
            for k in (*HIGHER, "train_gpu_s"):
                m[k], m[k + "_sd"] = st.mean(x[k] for x in g), st.stdev(x[k] for x in g)
            b = cells.get((n, "s2_freeendpoint"))
            if b:
                for k, up in HIGHER.items():
                    m[f"gain_{k}"] = (m[k] - b[k]) * (1 if up else -1)
                    m[f"z_{k}"] = m[f"gain_{k}"] / ((m[k + "_sd"] ** 2 + b[k + "_sd"] ** 2) / 3) ** 0.5
            cells[n, arm] = m
            rows += g + [m]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(cd.E / "tracker/op_trial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: f"{x:.5g}" if isinstance(x, float) else x for k, x in r.items()} for r in rows)
    for r in rows:
        print({k: (round(x, 4) if isinstance(x, float) and k != "heldout_mmd" else x) for k, x in r.items() if k not in ("gpu", "val_cost")})

    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5), constrained_layout=True, width_ratios=(1, 1))
    for ax, n in zip(axes, (4, 6)):
        W = np.stack([w for w, _ in weights[n, BASIS]])  # [seed, band, step, source]
        S = np.stack([w for w, _ in weights[n, "s2_freeendpoint"]])  # [seed, step, source]
        pairs = [(k, j) for k in range(n) for j in range(k + 1)]
        D = np.stack([W[:, :, k, j] - W[:, :, k, j].mean(1, keepdims=True) for k, j in pairs], 1)  # [seed, pair, band], deviation from the band mean
        out[n] = dict(pairs=pairs, per_band=W.tolist(), s2=S.tolist(), t=[t for _, t in weights[n, BASIS]], t_s2=[t for _, t in weights[n, "s2_freeendpoint"]])
        m, agree = D.mean(0), (np.sign(D) == np.sign(D[:1])).all(0)
        top = np.abs(m).max()
        im = ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#ec4647", "#f0f0f0", "#257de0"]), vmin=-top, vmax=top, aspect="auto")
        for i, (k, j) in enumerate(pairs):
            for b in range(m.shape[1]):
                ax.text(b, i, f"{m[i, b]:+.2f}" + ("" if agree[i, b] else " ?"), ha="center", va="center", fontsize=7, color="white" if abs(m[i, b]) > 0.6 * top else "#191919")
            print(f"N{n} x{k + 1}<-v{j} S2 {S[:, k, j].mean():+.3f} bands", " ".join(f"{v:+.3f}" for v in W[:, :, k, j].mean(0)), "| seeds agree on sign of deviation", agree[i].tolist())
        for k in range(1, n):
            ax.axhline(pairs.index((k, 0)) - 0.5, color="white", lw=2)
        ax.set_yticks(range(len(pairs)), [f"x{k + 1} ← v{j}" for k, j in pairs])
        ax.set_xticks([0, 3], ["low", "high"])
        ax.set_title(f"SiT NFE {n}: band weight minus the mean over bands", loc="left", fontsize=10)
        ax.set_xlabel("radial frequency band (3-seed mean; ? = seeds disagree in sign)", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.5)
    fig.savefig(cd.E / "trial_weights.png", dpi=160)
    (cd.E / "trial.json").write_text(json.dumps(cd.stamp(dict(cells={f"N{n} {a}": m for (n, a), m in cells.items()}, rows=rows, weights=out))))
