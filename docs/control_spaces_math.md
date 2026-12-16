# Control spaces S1-S4: representation, conversions, inclusion proofs

Code: `src/velocity_form.py` (rollout, conversions, named constraints), `src/control_spaces.py` (S1-S4).
Checks: `results/experiments/control_spaces/equivalence.py`.

## 1. Two coordinates for one solver

Backbone: VE denoiser `D(u, sigma)`. Flow time `t = 1/(1+sigma)`, `x = t u`, and

    v(x, t) = (D(x/t, sigma(t)) - x) / (1 - t)      <=>      D = x + (1 - t) v.

- **velocity_form**: `x_0 = (1 - t_0) z`; `x_{k+1} = alpha_k x_0 + sum_{j<=k} W[k,j] v_j`, `v_j = v(x_j, t_j)`, k = 0..N-1;
  sample `= O(x_N / t_N, sigma(t_N))`, where `O` is `backbone.sample_from`.
- **denoiser_form** (`tableau.py`): `u_k = a_k z + sum_{j<k} B[k,j] D_j`, `D_j = D(u_j, s_j)` (default `s = a`);
  sample `= O(u_N, a_N)`.
- **Independent evaluation coordinates** (learned baselines with `s`): stage j evaluates time `tau_j = 1/(1+s_j)` at the
  point `u_j = x_j / t_j`. The network sees `y_j = tau_j u_j`, and `v_j = (D(u_j, sigma(tau_j)) - tau_j u_j) / (1 - tau_j)`.
  `grid_coupling` means `tau = t[:N]`.

**Lemma 1 (exact conversion).** Set `t_k = 1/(1+a_k)`, `x_k = t_k u_k` and substitute `D_j = tau_j u_j + (1 - tau_j) v_j`
into the denoiser recursion. The result is a velocity_form with the same states, the same network calls and the same
sample. Conversely, substitute `v_j = (D_j - tau_j u_j)/(1 - tau_j)`. *Proof.* Both recursions are linear in `z` and the
past network outputs. At every stage they call the network at the same input (`(u_j, s_j)` in VE coordinates is
`(y_j, tau_j)` in flow coordinates), so the outputs agree by induction. `x_0 = t_0 a_0 z = (1 - t_0) z`. The sample
is `O(x_N/t_N, sigma(t_N)) = O(u_N, a_N)`. The code traces both maps on basis vectors in float64
(`denoiser_to_velocity`, `velocity_to_denoiser`), and the maps are differentiable in the controls. Without
`grid_coupling` the state grid `t` is a gauge: `(t_k, x_k) -> (c t_k, c x_k)` leaves the network inputs `y_j`
unchanged. The conversion uses `t = 1/(1+a)`.

## 2. constant_velocity_exactness in both coordinates (with grid_coupling)

**Lemma 2.** A denoiser_form tableau with `s = a` has noise coefficients equal to its levels and row sums
`sum_j B[k,j] = 1 - a_k/a_0` (the `tableau.Tableau` family) **iff** its velocity_form has `alpha_k = 1` and
`sum_j W[k,j] = t_{k+1} - t_0`.

*Proof (=>).* Take every `v_j` equal to one formal vector `c`, and suppose by induction that `x_j = x_0 + (t_j - t_0) c`
for j < k. Then `D_j = x_j + (1 - t_j) c = x_0 + (1 - t_0) c =: d` is the same for every j < k. So
`u_k = a_k z + (1 - a_k/a_0) d`, and with `t_k a_k = 1 - t_k`, `x_0 = (1 - t_0) z`:
`x_k = t_k u_k = [(1 - t_k) x_0 + (t_k - t_0) d] / (1 - t_0) = x_0 + (t_k - t_0) c`. The velocity_form gives
`x_k = alpha_{k-1} x_0 + (sum_j W[k-1,j]) c` as an identity in the independent symbols `(x_0, c)`. Hence `alpha = 1`
and the row sums are `t_k - t_0`.
*(<=).* Take every `D_j` equal to one formal vector `d`, and suppose by induction that
`x_j = (1 - t_j) z + (t_j - t_0)/(1 - t_0) d`. Then `v_j = (d - x_j)/(1 - t_j) = d/(1 - t_0) - z =: c` is the same for
every j. So `x_k = x_0 + (t_k - t_0) c = (1 - t_k) z + (t_k - t_0)/(1 - t_0) d`, and `u_k = x_k / t_k` has noise
coefficient `sigma(t_k)` and `d`-coefficient `1 - sigma(t_k)/sigma(t_0)`. []

Constant-denoiser exactness and constant-velocity exactness are therefore the same condition. Along an exact
trajectory, a constant velocity makes the denoiser output constant, and a constant denoiser output makes the velocity
constant. The coordinates match one-to-one: `(log a_1..a_N, B below the sub-diagonal)` <-> `(t_1..t_N, W subject to N row
sums)`, N + N(N-1)/2 free coordinates on each side.

## 3. The spaces

| space | free coordinates | fixed |
|---|---|---|
| `S1_restricted_history` | levels (fixed_endpoint: N softmax logits of the log-sigma steps from a0 to a_end; free: log sigma_1..sigma_N); C[k,k-1], C[k,k-2] | a0; a_end if fixed_endpoint |
| `S2_full_history` | log a_1..a_N; B below the sub-diagonal (`tableau.Tableau`) | a0 |
| `S3_unrestricted_weights` | log sigma(t_1..t_{N-1}); log sigma(t_N) only for VE outputs; W (lower triangular) | a0, alpha = 1; t_N for flow outputs |
| `S4_unrestricted_causal` | log sigma(t_1..t_{N-1}); alpha; W (lower triangular) | a0, t_N |

S1 step: `u_{k+1} = r_k u_k + (1 - r_k) sum_{j=k-2..k} c_kj D_j` with `r_k = sigma_{k+1}/sigma_k` and
`c_kk = 1 - c_k,k-1 - c_k,k-2`. This is `oc_edm2.rollout` with `C * mask`.

**Terminal coordinate.** For every backbone the sample map is linear: `O(x_N/t_N, sigma(t_N)) = lambda(t_N) x_N`. For
flow backbones (`LatentFlow`: `O(u, a) = u/(1+a)`) `lambda = 1`. For VE outputs (EDM, EDM2, the toys: `O` is the
identity) `lambda = 1/t_N`.
- S1 and S2 keep `t_N` (`a_N`) free (the directive). It enters the last row sum, and for VE outputs it also enters
  `lambda`.
- S3: if `lambda` is constant, `t_N` does not change the output, so it is fixed. If not, `t_N` scales the whole output,
  `x_0` term included, while `alpha = 1` and the row sums are free. It explicitly changes the output and stays free.
- S4: `t_N` is fixed (redundant). Any `t_N` change is absorbed by `alpha_{N-1}, W[N-1] -> (lambda(t_N)/lambda(t_bar)) (...)`.
`control_spaces.terminal_changes_output` decides this per backbone from `sample_from`.

## 4. Inclusions U1 ⊆ U2 ⊆ U3 ⊆ U4

Here `U_i` is the set of samplers (maps from noise and network to samples) that `S_i` realizes. Each step below gives an
explicit point of the next space with the identical velocity_form `(alpha, W, t)` (up to round-off), so the samples are
identical for every network (`embed()`).

**U1 ⊆ U2.** Take an S1 point with levels `sigma` and history `C`. Its denoiser_form is `a = sigma`, `B[0] = 0`,
`B[k+1] = r_k B[k] + (1 - r_k) c_k`.
- Noise coefficient: `a_{k+1} = r_k a_k = sigma_{k+1}`.
- Row sums, by induction: `sum B[k+1] = r_k (1 - a_k/a_0) + (1 - r_k) = 1 - a_{k+1}/a_0`.
- Evaluation is at `a` (no offsets), so `grid_coupling` holds.

So the point lies in the `Tableau` family, which is S2 by Lemma 2. Its S2 coordinates are `log a_{1..N}` and
`B` below the sub-diagonal. `Tableau.build` rebuilds the sub-diagonal from the same row sums. A fixed endpoint
`a_N = a_end` is one admissible value of S2's free `log a_N`, so U1(fixed_endpoint) ⊆ U1(free) ⊆ U2.

Strictness: `c_kj = 0` for `j < k-2`, which excludes 1 weight at N = 4 and 6 at N = 6.

**U2 ⊆ U3.** An S2 point has `alpha = 1` (Lemma 2), so it lies in S3 with the same `t_1..t_{N-1}` and `W`.
- If `t_N` is free in S3, take the same value.
- If `t_N` is fixed (`lambda = 1`), the output `x_N = x_0 + sum W v` does not depend on it. The embedding carries S2's
  `t_N` as S3's fixed value.

**U3 ⊆ U4.** Take `alpha = 1` and the same `W` and times. S4 fixes `t_N` at S3's value. If S4 is given another fixed
value `t_bar`, rescale the last row by `lambda(t_N)/lambda(t_bar)`, which gives the same output by linearity of the
sample map.

**Common initialisation.** The DDIM / Euler tableau (`tableau.ddim(backbone.grid(N))`) is the point `C = 0` of S1 (both
endpoint settings). `S2.euler` builds the same tableau, and `S3.euler` / `S4.euler` are its exact embedding. Euler
therefore lies in S1, and all four spaces start from the identical solver.

## 5. Computational checks (`equivalence.py cpu`)

- Embedding chains S1 -> S4 run on the historical EDM2 S1 controls, S2 -> S4 on paper-solver controls, and S3 -> S4 on
  random S3 points.
- The Euler point is built in all four spaces at N = 4 and 6.
- Max |sample difference| is at most 5e-15 (float64) in every case. The named-constraint predicates of the embedded
  point are unchanged.
