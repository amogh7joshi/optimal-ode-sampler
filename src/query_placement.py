"""Query placement: where S2's first network call is made (Directive I; discrete problem only).

S2 makes its first call on x_0 = (1 - t_0) z at level t_0. Here a call-free step x_0 -> x~ = c x_0 is inserted and the first call is made on x~
at level tau, t_0 >= tau >= t_1 as noise levels (between the start and the first later level). Every later state keeps S2's form,
    u_k = a_k z + sum_{j < k} B[k, j] D_j,   sum_j B[k, j] = 1 - a_k / a_0,   D_0 = D(c x_0 / t(tau), tau),
with t(sigma) = 1 / (1 + sigma) the flow time; N network calls. tau = a_0, c = 1 is S2.
Coordinates: r in [0, 1] with t(tau) = t(a_0) + r (t(a_1) - t(a_0)), and c. r = 0 is a bound: project() puts r back into [0, 1] after each
optimizer step, so the one-sided start r = 0 can move and cannot get stuck below it.
query_place: off (S2), fixed (r and c held: give tau and c), learned (r and c trained from S2's start: r = 0, c = 1).

Relation to the analytical first step (AFS, tableau.py), from_afs(): AFS is an (N + 1)-stage tableau whose stage 0 is D_0 = eps z with
eps = a_0 (1 - a_0 / sqrt(1 + a_0^2)) ~ 1 / (2 a_0), no call. Its first call is on (a_1 + B[1, 0] eps) z at the learned level a_1: a member of
the family with tau = a_1, c = that coefficient over (1 + a_1)(1 - t_0). But its weights B[k, 0], k >= 2, are free and multiply a term that is
practically zero, so the weights on the N network outputs sum to 1 - a_k / a_0 - B[k, 0]: S2's row-sum rule is dropped (N extra numbers, the
"slack"). AFS = query placement + free row sums; with zero slack it is in the family.
"""
import math

import torch

import control_spaces
import tableau

NAME = "S2_query_placement"
METHOD_VERSION = "s2_query_placement_v1"
MODES = ("off", "fixed", "learned")


def flow_time(level):
    return 1 / (1 + level)


class QueryPlaced:
    """S2's own coordinates (log_a, free_B of the free-endpoint S2) plus r and c."""

    def __init__(self, s2: control_spaces.S2FullHistory, mode: str = "learned", r: float = 0.0, c: float = 1.0):
        assert mode in MODES and s2.tab.end is None and 0 <= r <= 1
        assert mode != "off" or (r, c) == (0.0, 1.0)
        self.s2, self.mode, self.n = s2, mode, s2.tab.free_B.shape[1]
        make = lambda v: torch.tensor([float(v)], dtype=s2.tab.free_B.dtype, device=s2.tab.free_B.device).requires_grad_(mode == "learned")  # noqa: E731
        self.params = dict(log_a=s2.tab.log_a, free_B=s2.tab.free_B, r=make(r), c=make(c))

    @classmethod
    def euler(cls, backbone, n: int, mode: str = "learned", tau: float | None = None, c: float = 1.0) -> "QueryPlaced":
        """S2's standard start; fixed: with the first call placed at (tau, c)."""
        point = cls(control_spaces.euler("S2_full_history", backbone, n), mode)
        if mode == "fixed":
            point.place(tau, c)
        return point

    @torch.no_grad()
    def place(self, tau: float, c: float) -> None:
        a = self.s2.tab.build(torch.float64)[0]
        r = (flow_time(tau) - flow_time(a[0])) / (flow_time(a[1]) - flow_time(a[0]))
        assert -1e-9 <= float(r) <= 1 + 1e-9, f"tau {tau} is outside [{float(a[1])}, {float(a[0])}]"
        self.params["r"].fill_(float(r))
        self.params["c"].fill_(c)

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        """r with the levels, c with the weights."""
        learned = self.mode == "learned"
        return [dict(params=[self.params["log_a"]] + [self.params["r"]] * learned, lr=lr_grid),
                dict(params=[self.params["free_B"]] + [self.params["c"]] * learned, lr=lr_weights)]

    @torch.no_grad()
    def project(self) -> None:
        self.params["r"].clamp_(0, 1)

    def query(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(C, tau): the first call is on C z at level tau."""
        if self.mode == "off":
            return a[0], a[0]
        t0, r, c = flow_time(a[0]), self.params["r"].double()[0], self.params["c"].double()[0]
        t = t0 + r * (flow_time(a[1]) - t0)
        return c * (1 - t0) / t, (1 - t) / t

    def generate(self, backbone, z: torch.Tensor, y, grad: bool = False) -> torch.Tensor:
        if self.mode == "off":
            return self.s2.generate(backbone, z, y, grad)  # S2's own path
        a, B = self.s2.tab.build(torch.float64)
        C, tau = self.query(a)
        u = tableau.rollout(lambda v, s: backbone.denoise(v, s, y), z, a.to(z.dtype), B.to(z.dtype), grad, query=(C.to(z.dtype), tau.to(z.dtype)))
        return backbone.sample_from(u, a[-1].to(z.dtype))

    def progress(self) -> str:
        with torch.no_grad():
            a = self.s2.tab.build(torch.float64)[0]
            return f"a_N {a[-1].item():.3g} tau {self.query(a)[1].item():.4g} c {self.params['c'].item():.4g}"


def save(path, point: QueryPlaced, **meta) -> None:
    a, B = (v.detach() for v in point.s2.tab.build(torch.float64))
    C, tau = (v.item() for v in point.query(a))
    tableau.save(path, a, B, **meta, space=NAME, sampler_version=METHOD_VERSION, query_place=point.mode,
                 query=dict(tau=tau, c=point.params["c"].item(), r=point.params["r"].item(), coefficient=C),
                 params={k: v.detach().double().tolist() for k, v in point.params.items()}, constants=dict(a0=point.s2.tab.a0))


def restore(saved: dict, device="cuda") -> QueryPlaced:
    p = saved["params"]
    s2 = control_spaces.restore(dict(space="S2_full_history", params=dict(log_a=p["log_a"], free_B=p["free_B"]), constants=saved["constants"]), torch.float32, device)
    return QueryPlaced(s2, saved["query_place"], p["r"][0], p["c"][0])


def from_afs(a: torch.Tensor, B: torch.Tensor) -> dict:
    """The AFS tableau (a [N+2], B [N+2, N+1]) as an N-call sampler: levels [a_0, a_2..], weights on the network outputs, the first call (C, tau, c), the
    slack B[k, 0] and the exact noise coefficients. fp64."""
    a, B = a.double(), B.double()
    a0 = a[0]
    eps = a0 * (1 - a0 / math.sqrt(1 + float(a0) ** 2))
    levels, slack = torch.cat([a[:1], a[2:]]), torch.cat([torch.zeros_like(a[:1]), B[2:, 0]])
    weights = torch.cat([torch.zeros_like(B[:1, 1:]), B[2:, 1:]])
    C = a[1] + B[1, 0] * eps
    return dict(levels=levels, weights=weights, C=C, tau=a[1], c=C * flow_time(a[1]) / (1 - flow_time(a0)), slack=slack, noise=levels + slack * eps, eps=eps)


def drop_slack(m: dict) -> torch.Tensor:
    """The AFS weights with S2's row sums restored by the newest output's weight (the entry S2 derives from the row sum)."""
    W = m["weights"].clone()
    n = W.shape[1]
    for k in range(1, n + 1):
        W[k, k - 1] += (1 - m["levels"][k] / m["levels"][0]) - W[k].sum()
    return W
