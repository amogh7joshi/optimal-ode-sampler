"""Tables of matrix_sanity (CPU): report.md (P0, P1, P2), coefficients.tex, tracker/matrix_sanity.csv; with --panel also reproduction_panel.png (GPU, VAE decode).
Reads reproduction/*.json and recovery/*.json; cells not yet run are listed as missing.  python results/experiments/matrix_sanity/collect.py [--panel]"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3] / "src")]
import classical  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/matrix_sanity")
EXACT, NEAR = 1e-20, 1e-4  # relative loss (MSE / output variance): float64 round-off; output error below 1% of the output sd
NAMES = dict(sit="SiT-XL/2", edm2="EDM2-S")
STRUCT = dict(solver="solver's entries", base="base sampler (tied rows)", linear="full linear rule")


P0 = """## P0 the step and where the code holds it

x_{k+1} = alpha_k x_k + sum_{j<=k} M_kj v(x~_j, tau_j). No tensor is called M: the code trains the same sampler on denoiser outputs and derives M.

| symbol | in the code |
|---|---|
| M | trained as `free_B` (B below its sub-diagonal, `src/tableau.py` Tableau); the sub-diagonal is filled in from the row sums by `Tableau.build`. `velocity_form.denoiser_to_velocity` gives the cumulative W (from x_0); M_k = W_k - W_{k-1} when alpha = 1 |
| alpha | not stored in the base sampler (1). `params["alpha"]` in `control_spaces.S4UnrestrictedCausal`, there multiplying x_0, not x_k |
| grid | `log_a` (log a_1..a_N), a_0 fixed (`Tableau.a0`); flow time t = 1 / (1 + a) |
| free endpoint | the last entry of `log_a` |
| tau | equal to the grid; only the first call can move: `params["r"]` in `src/query_placement.py` (all stages: `ds` in `src/relaxations.py`) |
| c | `params["c"]` in `src/query_placement.py`; 1 in the base sampler |
| guidance | `backbone.guidance`, one fixed number inside `backbone.denoise` (SiT 1.375, EDM2 1.4); not trained. Relaxed guidance: `E` in `src/relaxed_guidance.py` |
"""


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def f(v):
    return "0" if v == 0 else f"{v:.1e}"


def tex_matrix(rows):
    return r"\begin{pmatrix}" + r" \\ ".join(" & ".join(r) for r in rows) + r"\end{pmatrix}"


def tex() -> str:
    z = "0"
    sym = dict(
        euler=[["h_0", z, z, z], [z, "h_1", z, z], [z, z, "h_2", z], [z, z, z, "h_3"]],
        ab2=[["h_0", z, z, z], [r"-\frac12 h_1", r"\frac32 h_1", z, z], [z, r"-\frac12 h_2", r"\frac32 h_2", z], [z, z, r"-\frac12 h_3", r"\frac32 h_3"]],
        ab3=[["h_0", z, z, z], [r"-\frac12 h_1", r"\frac32 h_1", z, z], [r"\frac5{12} h_2", r"-\frac{16}{12} h_2", r"\frac{23}{12} h_2", z], [z, r"\frac5{12} h_3", r"-\frac{16}{12} h_3", r"\frac{23}{12} h_3"]],
        heun=[["H_0", z, z, z], [r"-\frac12 H_0", r"\frac12 H_0", z, z], [z, z, "H_1", z], [z, z, r"-\frac12 H_1", r"\frac12 H_1"]],
        ipndm=[["h_0", z, z, z], [r"-\frac12 h_1", r"\frac32 h_1", z, z], [r"\frac5{12} h_2", r"-\frac{16}{12} h_2", r"\frac{23}{12} h_2", z],
               [r"-\frac9{24} h_3", r"\frac{37}{24} h_3", r"-\frac{59}{24} h_3", r"\frac{55}{24} h_3"]],
        dpmpp2m=[["h_0", z, z, z], ["-c_1 h_1", "(1+c_1) h_1", z, z], [r"-c_1 c_2 \frac{h_1 h_2}{g_2}", r"c_2 \frac{h_2}{g_2}\,(c_1 h_1 - g_2)", "(1+c_2) h_2", z], [z, z, z, "h_3"]])
    grid = dict(heun=r"$(L_0, L_1, L_1, L_2, L_2)$")
    out = [r"% Classical solvers as points of our family, N = 4 network calls; needs amsmath, booktabs", r"\begin{table}[t]", r"\centering", r"\renewcommand{\arraystretch}{1.25}", r"\small",
           r"\caption{Classical solvers in the matrix form $x_{k+1} = \alpha_k x_k + \sum_{j \le k} M_{kj}\, v(x_j, \tau_j)$ at $N = 4$ network calls. Every solver has $\alpha_k = 1$ and row sums"
           r" $\sum_j M_{kj} = h_k = \tau_{k+1} - \tau_k$, so all of them lie in the base sampler. Heun takes two steps $H_m = L_{m+1} - L_m$ and repeats grid points."
           r" For DPM-Solver++(2M), $g_k = 1 - \tau_k$ for flow models and $g_k = -\tau_k$ for noise-level models,"
           r" $c_k = \frac{\lambda_{k+1} - \lambda_k}{2(\lambda_k - \lambda_{k-1})}$ with $\lambda$ the log signal-to-noise ratio, and $c_1 = 0$ for flow models started at $\tau_0 = 0$.}",
           r"\label{tab:classical-matrices}", r"\begin{tabular}{lll}", r"\toprule", r"Solver & $M$ & Grid $\tau_0, \dots, \tau_4$ \\", r"\midrule"]
    out += [f"{classical.LABELS[s]} & ${tex_matrix(sym[s])}$ & {grid.get(s, 'solver grid')} \\\\[6ex]" for s in classical.SOLVERS]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "", "% Numerical values on the grids used in the experiments"]
    for kind, model in (("flow", "SiT, uniform flow time"), ("ve", r"EDM2, noise levels, $\rho = 7$")):
        for n in (4, 6):
            out += [r"\begin{table}[t]", r"\centering", r"\scriptsize", rf"\caption{{Coefficients $M$ at $N = {n}$ ({model}); $\alpha_k = 1$ throughout.}}", r"\begin{tabular}{ll}", r"\toprule"]
            for s in classical.SOLVERS:
                _, M, t = classical.matrix(s, n, kind)
                num = lambda v: "0" if v == 0 else f"{v:.4g}"  # noqa: E731
                cells = [[num(M[k, j]) if j <= k else "" for j in range(n)] for k in range(n)]
                out.append(rf"{classical.LABELS[s]} & ${tex_matrix(cells)}$ \\ & grid $({', '.join(num(v) for v in t)})$ \\[1ex]")
            out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def symbolic_check() -> float:
    """The LaTeX entries of DPM-Solver++(2M), row 3, against classical.matrix."""
    worst = 0.0
    for kind in ("flow", "ve"):
        _, M, s = classical.matrix("dpmpp2m", 4, kind)
        h, g = np.diff(s), 1 - s if kind == "flow" else -s
        c1, c2 = M[1, 1] / h[1] - 1, M[2, 2] / h[2] - 1
        worst = max(worst, abs(M[2, 0] + c1 * c2 * h[1] * h[2] / g[2]), abs(M[2, 1] - c2 * h[2] / g[2] * (c1 * h[1] - g[2])), abs(M[1, 0] + c1 * h[1]))
    return worst


def summary(c, exact, near, best, top) -> dict:
    n = len(c["runs"])
    return dict(part=f"recovery_{c['grid']}_grid", model=f"mixture_{c['target']}", nfe=4, solver=c["solver"], setting=c["structure"], restarts=n, noises=4096, free_numbers=len(c["truth"]), restarts_exact=len(exact), restarts_near=len(near),
                relative_mse=best["relative_loss"], max_coefficient_error=best["err_M"], max_coefficient_error_per_step=best["err_w"], max_log_grid_error=best["err_log_s"], near_largest_error_per_step=top,
                weakest_over_strongest_direction=c["singular_values"][-1] / c["singular_values"][0])


def coefficient_rows() -> list[dict]:
    out = []
    for kind, model in (("flow", "sit"), ("ve", "edm2")):
        for n in (4, 6):
            for s in classical.SOLVERS:
                _, M, t = classical.matrix(s, n, kind)
                out += [dict(part="coefficients", model=model, nfe=n, solver=s, row=k + 1, alpha=1, grid_start=float(f"{t[k]:.6g}"), grid_end=float(f"{t[k + 1]:.6g}"), **{f"M{j + 1}": float(f"{M[k, j]:.6g}") for j in range(k + 1)}) for k in range(n)]
    return out


def main() -> None:
    assert symbolic_check() < 1e-12, symbolic_check()
    track, text = coefficient_rows(), ["# matrix_sanity (Directive P)\n"]
    track += [dict(part="parameter_counts", nfe=n, **{k: v for k, v in classical.counts(n).items() if k != "nfe"}) for n in (4, 6)]
    text += [P0, "### Parameter counts\n", md(["N", "base: formula", "base: code", "full linear, alpha_k k >= 1", "full linear in the code (S4: alpha_0 too)"], [list(classical.counts(n).values()) for n in (4, 6)])]
    rep = [r for p in sorted((E / "reproduction").glob("reproduction_*.json")) for r in json.loads(p.read_text())["rows"]]
    get = {(r["model"], r["nfe"], r["solver"], r["precision"], r["path"]): r for r in rep}
    rows, missing = [], []
    for model in ("sit", "edm2"):
        for n in (4, 6):
            for s in classical.SOLVERS:
                if (model, n, s, "strict", "matrix") not in get:
                    missing.append(f"{model} {n} {s}")
                    continue
                g = lambda path, prec="strict": get.get((model, n, s, prec, path))  # noqa: E731
                pair = lambda r: "" if r is None else f"{f(r['max_abs'])} / {f(r['rms'])}"  # noqa: E731
                m = g("matrix")
                rows.append([NAMES[model], n, classical.LABELS[s], m["count"], pair(m), pair(g("code")), pair(g("code_limit")), pair(g("floor")), pair(g("code", "production")), pair(g("floor", "production")), f"{m['ref_rms']:.2f}"])
    text += ["## P1 reproduction: max / RMS absolute difference of the final latents\n",
             md(["model", "NFE", "solver", "noises", "matrix form", "our code, training constants", "our code, start at t = 1e-8", "round-off floor", "our code, production precision", "its floor", "output RMS"], rows)]
    if missing:
        text.append("Missing: " + ", ".join(missing) + "\n")
    for r in rep:
        track.append(dict(part="reproduction", model=r["model"], nfe=r["nfe"], solver=r["solver"], setting=r["path"], precision=r["precision"], noises=r["count"], max_abs_diff=r["max_abs"], rms_diff=r["rms"], relative_rms_diff=r["rel_rms"]))
    p = E / "recovery/recovery_toy.json"
    if p.exists():
        toy = json.loads(p.read_text())
        cells = {(c["target"], c["solver"], c["structure"], c["grid"]): c for c in toy["cells"]}
        for grid in ("fixed", "free"):
            rows = []
            for t in ("uneven3", "ring8"):
                for st in STRUCT:
                    for s in classical.SOLVERS:
                        c = cells[t, s, st, grid]
                        best = min(c["runs"], key=lambda r: r["loss"])
                        exact, near = ([r for r in c["runs"] if r["relative_loss"] < v] for v in (EXACT, NEAR))
                        P = np.array([r["params"] for r in near])
                        i = int(np.ptp(P, 0).argmax()) if len(near) > 1 else None
                        spread = "" if i is None else f"{np.ptp(P, 0)[i]:.1e} ({c['names'][i]})"
                        rows.append([t, STRUCT[st], classical.LABELS[s], len(c["truth"]), f"{len(exact)}/5", f(best["relative_loss"]), f(best["err_w"]), f(best["err_M"])] + [f(best["err_log_s"])] * (grid == "free")
                                    + [f"{len(near)}/5", f(max((r["err_w"] for r in near), default=float("nan"))), spread, f"{c['singular_values'][-1] / c['singular_values'][0]:.0e}"])
                        top = max((r["err_w"] for r in near), default=float("nan"))
                        track.append(summary(c, exact, near, best, top))
                        for r in c["runs"]:
                            track.append(dict(part=f"recovery_{grid}_grid_run", model=f"mixture_{t}", nfe=4, solver=s, setting=st, restart=r["restart"], noises=toy["noises"], max_coefficient_error=r["err_M"], max_coefficient_error_per_step=r["err_w"],
                                              max_log_grid_error=r["err_log_s"], final_mse=r["loss"], relative_mse=r["relative_loss"], weakest_over_strongest_direction=c["singular_values"][-1] / c["singular_values"][0]))
            text += [f"## P2{'a' if grid == 'fixed' else 'b'} mixture, NFE 4, grid {grid}\n",
                     md(["target", "structure", "solver", "free numbers", "restarts at round-off", "best relative loss", "best: max error / step", "best: max |M - M*|"] + ["best: max |log grid error|"] * (grid == "free")
                        + ["restarts below 1e-4", "their largest error / step", "their largest spread", "weakest / strongest direction"], rows)]
        p = E / "recovery/recovery_toy_heun40.json"
        if p.exists():
            rows = []
            for c in sorted(json.loads(p.read_text())["cells"], key=lambda c: (c["grid"], c["target"], c["structure"])):
                best = min(c["runs"], key=lambda r: r["loss"])
                exact, near = ([r for r in c["runs"] if r["relative_loss"] < v] for v in (EXACT, NEAR))
                rows.append([c["target"], STRUCT[c["structure"]], c["grid"], f"{len(exact)}/40", f(best["relative_loss"]), f(best["err_w"]), f(best["err_log_s"])])
                track.append(summary(c, exact, near, best, max((r["err_w"] for r in near), default=float("nan"))))
            text += ["## Heun with 40 restarts\n", md(["target", "structure", "grid", "restarts at round-off", "best relative loss", "its max error / step", "its max |log grid error|"], rows)]
        text += ["## Independent directions of the full linear rule (alpha_0 included), N = 4\n", md(["target", "at", "parameters", "smallest singular value", "without alpha_0", "effect of alpha_0", "part not explained by the others"],
                 [[r["target"], r["at"], r["parameters"], f(r["smallest"]), f(r["smallest_without_alpha0"]), f(r["alpha0_effect"]), f(r["alpha0_effect_not_explained_by_the_rest"])] for r in toy["ranks"]])]
    for s in ("euler", "ab3"):
        p = E / f"recovery/recovery_sit_{s}.json"
        if not p.exists():
            text.append(f"Missing: P2c {s}\n")
            continue
        r = json.loads(p.read_text())
        text += [f"## P2c SiT, NFE 4, {classical.LABELS[s]} ({r['count']} noises): max |M - M*| {f(r['max_error_M'])}, relative loss {f(r['relative_loss'])}\n",
                 md(["entry", "true", "start", "recovered", "error"], [[f"M{e}", f"{a:.6f}", f"{b:.6f}", f"{c:.6f}", f(abs(a - c))] for e, a, b, c in zip(r["entries"], r["true"], r["start"], r["recovered"])])]
        track += [dict(part="recovery_sit_entries", model="sit", nfe=4, solver=s, row=e[0], column=e[1], true=a, start=b, recovered=c) for e, a, b, c in zip(r["entries"], r["true"], r["start"], r["recovered"])]
        track.append(dict(part="recovery_sit", model="sit", nfe=4, solver=s, setting="solver", restart=0, noises=r["count"], max_coefficient_error=r["max_error_M"], max_coefficient_error_per_step=r["max_error_w"], final_mse=r["loss"],
                          relative_mse=r["relative_loss"], weakest_over_strongest_direction=r["singular_values"][-1] / r["singular_values"][0]))
    (E / "report.md").write_text("\n".join(text))
    (E / "coefficients.tex").write_text(tex())
    keys = list(dict.fromkeys(k for r in track for k in r))
    (E / "tracker").mkdir(exist_ok=True)
    with open(E / "tracker/matrix_sanity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(track)
    print("\n".join(text))


def panel(n: int = 6) -> None:
    """Rows: reference code, our code with the solver's coefficients, 10 x |difference|; columns: solvers; first evaluation noise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    import backbones
    fig, ax = plt.subplots(6, 6, figsize=(13, 13.4))
    for b, model in enumerate(("sit", "edm2")):
        net = backbones.load(model, fast=False)
        for i, s in enumerate(classical.SOLVERS):
            z = np.load(E / f"reproduction/latents_{model}_{s}_{n}.npz")
            with torch.no_grad():
                a, o = (net.images(torch.tensor(z[k][1:2]).cuda())[0].permute(1, 2, 0).float().cpu().numpy() for k in ("reference", "code"))
            for r, im in enumerate((a, o, np.clip(10 * np.abs(a - o), 0, 1))):
                q = ax[3 * b + r, i]
                q.imshow(im), q.set_xticks([]), q.set_yticks([])
                if i == 0:
                    q.set_ylabel(f"{NAMES[model]}\n" + ("reference code", "our sampler", "10 x |difference|")[r], fontsize=9)
                if r == 0:
                    q.set_title(classical.LABELS[s], fontsize=10)
        del net
    fig.suptitle(f"Same noise, NFE {n}: classical solver code and our sampler with that solver's coefficients", fontsize=12)
    fig.tight_layout()
    fig.savefig(E / "reproduction_panel.png", dpi=110)


if __name__ == "__main__":
    panel() if "--panel" in sys.argv else main()
