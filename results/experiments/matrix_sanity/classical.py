"""Classical solvers written as points of our family, in incremental matrix form (Directive P).

    x_{k+1} = alpha_k x_k + sum_{j <= k} M[k, j] v_j,   v_j = v(x_j, s_j),   k = 0..N-1,   x_N = the sample.
flow (SiT)     : x at flow time s (0 noise, 1 data), v = the network's velocity,      D = x + (1 - s) v.
VE   (EDM2, toy): x at noise level s,                v = (x - D(x, s)) / s,           D = x - s v.
Both read D = x + g(s) v with g = 1 - s (flow) or -s (VE), and in both the base sampler (S2) is alpha = 1, sum_j M[k, j] = s_{k+1} - s_k.

matrix() holds the hand derivation; every solver below has alpha = 1. With h_k = s_{k+1} - s_k:
  euler, ab2, ab3, ipndm (= ab4): M[k, k - i] = h_k beta_i of the order min(order, k + 1), constant-step weights beta (as the reference codes).
  heun: N = 2S calls on the levels L_0..L_S; states s = L_0, L_1, L_1, L_2, L_2, ...: the predictor x_{2m+1} = x_{2m} + h v_{2m} sits at L_{m+1}
        and the corrector is a zero-length step x_{2m+2} = x_{2m+1} - h/2 v_{2m} + h/2 v_{2m+1}.
  dpmpp2m: x_{k+1} = rho x_k + (1 - rho) [(1 + c_k) D_k - c_k D_{k-1}], 1 - rho = h_k / g_k. Put D_j = x_j + g_j v_j and
        x_{k-1} = x_k - sum_j M[k-1, j] v_j: the x_k terms add up to rho + (1 - rho) = 1, so alpha_k = 1, and
        M[k, k] = h_k (1 + c_k),   M[k, j < k] = c_k (h_k / g_k) (M[k-1, j] - g_{k-1} [j = k-1]).
        c_k = (lambda_{k+1} - lambda_k) / (2 (lambda_k - lambda_{k-1})), lambda = log(signal / noise); c = 0 on the first step, the last step
        (lower_order_final) and, for flow, on step 1 (lambda_0 = -inf there).
"""
import math

import numpy as np
import torch

ADAMS = {1: [1], 2: [3 / 2, -1 / 2], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}
SOLVERS = ("euler", "ab2", "ab3", "heun", "ipndm", "dpmpp2m")
LABELS = dict(euler="Euler", ab2="Adams-Bashforth 2", ab3="Adams-Bashforth 3", heun="Heun", ipndm="iPNDM", dpmpp2m="DPM-Solver++(2M)")
ORDER = dict(euler=1, ab2=2, ab3=3, ipndm=4)


def levels(solver: str, n: int, kind: str, first: float = 0.0, last: float = 1.0) -> np.ndarray:
    """The solver's own grid: uniform flow time (ends first, last) or EDM rho = 7 noise levels; heun has n / 2 steps."""
    m = n // 2 if solver == "heun" else n
    if kind == "flow":
        L = np.arange(m + 1) / m
        L[0], L[-1] = first, last
        return L
    e = 80.0 ** (1 / 7), 0.002 ** (1 / 7)
    return (e[0] + np.arange(m + 1) / m * (e[1] - e[0])) ** 7


def matrix(solver: str, n: int, kind: str, L: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(alpha [N], M [N, N], s [N + 1])."""
    L = levels(solver, n, kind) if L is None else L
    s = np.array([L[(k + 1) // 2] for k in range(n + 1)]) if solver == "heun" else L
    h, M, alpha = np.diff(s), np.zeros((n, n)), np.ones(n)
    if solver in ORDER:
        for k in range(n):
            for i, b in enumerate(ADAMS[min(ORDER[solver], k + 1)]):
                M[k, k - i] = h[k] * b
    elif solver == "heun":
        for k in range(0, n, 2):
            M[k, k], M[k + 1, k], M[k + 1, k + 1] = h[k], -h[k] / 2, h[k] / 2
    else:
        g = 1 - s if kind == "flow" else -s
        lam = lambda k: math.log(s[k] / (1 - s[k])) if kind == "flow" else -math.log(s[k])  # noqa: E731
        for k in range(n):
            second = (2 if kind == "flow" else 1) <= k < n - 1
            c = (lam(k + 1) - lam(k)) / (2 * (lam(k) - lam(k - 1))) if second else 0.0
            M[k, k] = h[k] * (1 + c)
            for j in range(k):
                M[k, j] = c * h[k] / g[k] * (M[k - 1, j] - g[k - 1] * (j == k - 1))
    return alpha, M, s


def support(solver: str, n: int, kind: str) -> np.ndarray:
    """Structure used in the fits: the entries the solver uses (a band for Adams), plus nothing else."""
    return np.abs(matrix(solver, n, kind)[1]) > 0


def rollout(v, x: torch.Tensor, alpha, M, s) -> torch.Tensor:
    """The incremental matrix form itself; v(x, level) is the velocity."""
    vs = []
    for k in range(len(M)):
        vs.append(v(x, s[k]))
        x = float(alpha[k]) * x
        for j, w in enumerate(vs):
            if M[k, j] != 0:
                x = x + float(M[k, j]) * w
    return x


def to_denoiser_form(M: np.ndarray, s: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(a [N + 1], B [N + 1, N]) of tableau.py for alpha = 1: the coordinates our code trains. u = x / s for flow, u = x for VE."""
    n, eye = len(M), np.eye(len(M) + 1)  # basis [z, D_0 .. D_{N-1}]
    a = (1 - s) / s if kind == "flow" else s
    scale, g = (s, 1 - s) if kind == "flow" else (np.ones(n + 1), -s)
    x, vs, rows = scale[0] * a[0] * eye[0], [], []
    for k in range(n + 1):
        rows.append(x / scale[k])
        if k < n:
            vs.append((eye[k + 1] - x) / g[k])
            x = x + sum(M[k, j] * w for j, w in enumerate(vs))
    U = np.stack(rows)
    assert np.allclose(U[:, 0], a, rtol=1e-8, atol=1e-10), "noise coefficients differ from the levels: alpha = 1 with tied rows is violated"
    return a, U[:, 1:]


def counts(n: int) -> dict[str, int]:
    """Free numbers by formula and as stored in the code (elements the optimizer can move)."""
    import control_spaces
    import tableau

    class Ve:  # the two attributes the constructors read
        a0, a_end, device = 80.0, 0.002, "cpu"
        grid = staticmethod(lambda m: levels("euler", m, "ve"))
        sample_from = staticmethod(lambda u, a: u)

    tab = tableau.Tableau(*tableau.ddim(Ve.grid(n)), device="cpu")
    s4 = control_spaces.S4UnrestrictedCausal.euler(Ve, n)
    low = n * (n + 1) // 2
    return dict(nfe=n, base_formula=low - n + (n - 1) + 1, base_code=tab.log_a.numel() + int(tab.below.sum()),
                linear_formula_alpha_from_1=low + (n - 1) + (n - 1), linear_code_S4=s4.params["log_a"].numel() + s4.params["alpha"].numel() + int(s4.tril.sum()))
