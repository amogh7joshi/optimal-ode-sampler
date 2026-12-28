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

    def __init__(self, s2: control_spaces.S2FullHistory, mode: str = "learned", r: float = 0.0, c: float = 1.0, dr=None):
        """dr: also free the row sums of all N rows (values, 0 = S2's rule); None: S2's rule."""
        assert mode in MODES and s2.tab.end is None and 0 <= r <= 1
        assert mode != "off" or (r, c) == (0.0, 1.0)
        self.s2, self.mode, self.n = s2, mode, s2.tab.free_B.shape[1]
        make = lambda v: torch.tensor([float(v)], dtype=s2.tab.free_B.dtype, device=s2.tab.free_B.device).requires_grad_(mode == "learned")  # noqa: E731
        self.params = dict(log_a=s2.tab.log_a, free_B=s2.tab.free_B, r=make(r), c=make(c))
        self.free_rows = dr is not None
        if self.free_rows:
            self.params["dr"] = torch.as_tensor(dr, dtype=s2.tab.free_B.dtype, device=s2.tab.free_B.device).clone().requires_grad_()

    @classmethod
    def euler(cls, backbone, n: int, mode: str = "learned", tau: float | None = None, c: float = 1.0, free_rows: bool = False) -> "QueryPlaced":
        """S2's standard start; fixed: with the first call placed at (tau, c)."""
        point = cls(control_spaces.euler("S2_full_history", backbone, n), mode, dr=[0.0] * n if free_rows else None)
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
                dict(params=[self.params["free_B"]] + [self.params["c"]] * learned + [self.params["dr"]] * self.free_rows, lr=lr_weights)]

    def tableau(self) -> tuple[torch.Tensor, torch.Tensor]:
        """S2's (a, B) in float64, with the row sums moved by dr."""
        a, B = self.s2.tab.build(torch.float64)
        return a, B + self.s2.tab.sub.double() * torch.cat([a.new_zeros(1), self.params["dr"].double()])[:, None] if self.free_rows else B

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
        a, B = self.tableau()
        C, tau = self.query(a)
        u = tableau.rollout(lambda v, s: backbone.denoise(v, s, y), z, a.to(z.dtype), B.to(z.dtype), grad, query=(C.to(z.dtype), tau.to(z.dtype)))
        return backbone.sample_from(u, a[-1].to(z.dtype))

    def progress(self) -> str:
        with torch.no_grad():
            a = self.s2.tab.build(torch.float64)[0]
            return f"a_N {a[-1].item():.3g} tau {self.query(a)[1].item():.4g} c {self.params['c'].item():.4g}"


class FixedFirstStep:
    """GENIE's fixed analytical first step inside S2 (Directive N): an (N + 1)-stage tableau with the call-free stage 0 (tableau.afs_denoise), all levels
    a_1..a_{N+1} learned, first network call on (a_1 / a_0) x_0 at a_1, and that step Euler: every later state carries it on only as (a_k / a_1) u_1, so
        B[k, 0] = a_k (1 / a_1 - 1 / a_0)   and the weights on the network outputs sum to 1 - a_k / a_1   (k = 2..N+1).
    S2's own rule restarted at the first call. S2 + AFS (tableau.Tableau with afs) is the same sampler with every B[k, 0] free: N more numbers.
    first_sum: free the weight sum of the first state after the first network call only (row k = 2), one number dr. Same start as S2 + AFS."""

    def __init__(self, backbone, n: int, first_sum: bool = False):
        a, B = tableau.ddim(backbone.grid(n + 1))
        dev, self.n, self.a0, self.first_sum = backbone.device, n, float(a[0]), first_sum
        one = torch.ones(n + 2, n + 1, dtype=torch.float64, device=dev)
        self.below, self.sub = one.tril(-2), one.tril(-1) - one.tril(-2)
        self.below[:, 0] = 0  # column 0 follows from the levels
        leaf = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)  # noqa: E731
        self.params = dict(log_a=leaf([math.log(v) for v in a[1:]]), free_B=leaf(B.tolist()) * self.below.float())
        if first_sum:
            self.params["dr"] = leaf([0.0])
        for p in self.params.values():
            p.requires_grad_()

    def build(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(a [N+2], B [N+2, N+1]) in float64: an AFS tableau (evaluate.py samples it with afs)."""
        a = torch.cat([self.params["log_a"].new_full((1,), self.a0, dtype=torch.float64), self.params["log_a"].double().exp()])
        first = torch.zeros_like(self.below)
        first[1:, 0] = 1
        column = first * (a * (1 / a[1] - 1 / a[0]))[:, None]  # row 1: 1 - a_1 / a_0, the analytic step itself
        W = self.params["free_B"].double() * self.below
        target = 1 - a / a[1]
        if self.first_sum:
            free = torch.nn.functional.one_hot(torch.tensor(2, device=a.device), len(a)).double() * self.params["dr"].double()
            target, column = target + free, column - first * free[:, None]  # taken from the call-free output's weight, as in S2 + AFS
        network = self.sub.clone()
        network[1, 0] = 0
        return a, column + W + network * (target - W.sum(1))[:, None]

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        return [dict(params=[self.params["log_a"]], lr=lr_grid), dict(params=[p for k, p in self.params.items() if k != "log_a"], lr=lr_weights)]

    def generate(self, backbone, z: torch.Tensor, y, grad: bool = False) -> torch.Tensor:
        a, B = (v.to(z.dtype) for v in self.build())
        return backbone.sample_from(tableau.rollout(lambda u, s: backbone.denoise(u, s, y), z, a, B, grad, afs=True), a[-1])

    def progress(self) -> str:
        with torch.no_grad():
            return f"a_N {self.params['log_a'][-1].exp().item():.3g} tau {self.params['log_a'][0].exp().item():.4g}" + (f" dr {self.params['dr'].item():.3g}" if self.first_sum else "")


def save(path, point: QueryPlaced, **meta) -> None:
    a, B = (v.detach() for v in point.tableau())
    C, tau = (v.item() for v in point.query(a))
    tableau.save(path, a, B, **meta, space=NAME, sampler_version=METHOD_VERSION, query_place=point.mode,
                 query=dict(tau=tau, c=point.params["c"].item(), r=point.params["r"].item(), coefficient=C),
                 params={k: v.detach().double().tolist() for k, v in point.params.items()}, constants=dict(a0=point.s2.tab.a0))


def restore(saved: dict, device="cuda") -> QueryPlaced:
    p = saved["params"]
    s2 = control_spaces.restore(dict(space="S2_full_history", params=dict(log_a=p["log_a"], free_B=p["free_B"]), constants=saved["constants"]), torch.float32, device)
    return QueryPlaced(s2, saved["query_place"], p["r"][0], p["c"][0], p.get("dr"))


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
