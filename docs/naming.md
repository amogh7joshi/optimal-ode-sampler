# Naming: canonical identifiers and the legacy migration map

Source: docs/cribs/DIRECTIVE_CONTROL_SPACES.md sections 1-4. Loader: `src/naming.py` (`classify_control(path)`, `classify_label(label)`).
Original result files and folders are not renamed. Paths below are relative to `results/experiments/` unless marked.

## 1. Canonical identifiers
Representations: `denoiser_form` (src/tableau.py: a_k, B, optional evaluation level s; formerly "tableau") and `velocity_form`
(x_{k+1} = alpha_k x_0 + sum_j W[k,j] v_theta(x_j, t_j)).

| Constraint | Definition |
|---|---|
| `constant_velocity_exactness` | alpha_k = 1 and sum_j W[k,j] = t_{k+1} - t_0 (legacy c1; in denoiser_form: row sums B = 1 - a_k/a_0, DDIM-step weights sum to 1) |
| `fixed_endpoint` | terminal integration coordinate prescribed (legacy c2) |
| `grid_coupling` | evaluation coordinates = numerical grid (legacy c3: tau_k = a_k; no xi offsets) |
| `fixed_initial_scale` | alpha_k = 1 (implied by exactness) |
| `restricted_denoiser_history` | each DDIM step mixes only the last three denoiser outputs D_k, D_{k-1}, D_{k-2}, weights summing to 1 |

| Space | Identifier | Restrictions (free terminal coordinate) |
|---|---|---|
| S1 | `S1_restricted_history` | restricted_denoiser_history + exactness + fixed_initial_scale + grid_coupling |
| S2 | `S2_full_history` | exactness + fixed_initial_scale + grid_coupling |
| S3 | `S3_unrestricted_weights` | fixed_initial_scale + grid_coupling |
| S4 | `S4_unrestricted_causal` | grid_coupling (causality only) |

No historical run is S3 or S4. Legacy words: `ours3`/`restricted`/`band` -> S1 (+ `fixed_endpoint` for every historical run);
`A4no2`/`FINAL A`/`FINAL B`/`ours full`/`recipe B` -> S2; `tableau` -> `denoiser_form`; c1/c2/c3 -> exactness/fixed_endpoint/grid_coupling.
`FINAL A` vs `FINAL B` differ only in the cost (cubic MMD on DINOv2-B CLS vs `mmd_patch` on [CLS; mean patch]); cost is not a constraint.

## 2. Config classes (what the stored code and controls actually are)
`config` ids are the values returned by `naming.classify_control`. Counts are control JSONs (a/B or dt/C) under results/experiments (2058 total, 0 unclassified).
"+FE" = carries `fixed_endpoint`. Numerical checks run on all 2058 files: band support of C, sigma_0 = 80, sigma_N = 0.002 (or the stored fixed value),
free-end vs fixed-end, xi = 0 where not xi, row sums = 1 - a_k/a_0 and tau = a for tableau controls, sum dt = 1 for flow controls.

| config | space | exact constraint set | n | what it is | evidence |
|---|---|---|---|---|---|
| `D_S1_fixed_end` | S1_restricted_history | S1 set + fixed_endpoint | 631 | EDM-family `ours3`: u_{k+1} = r u_k + (1-r) sum_{j in {k,k-1,k-2}} w_kj D_j, weights sum 1, sigma 80 -> 0.002 (softmax of log-sigma steps), xi = 0, no guidance weight learning. EDM2 (guided, w = 1.4), CIFAR/FFHQ/AFHQ (unconditional) | edm2_img512/scripts/oc_edm2.py:62-68 (mask i-j<=2), :71-76 (sigmas_from_w, fixed LOG_MIN), :94-107 (rollout, wts = [C, 1-sum C]); edm_cifar/scripts/oc_edm.py:26-31, :45-60; edm2_img512/scripts/design_edm2.py:35 (family default), :103-115 |
| `D_S1_free_end` | S1_restricted_history | S1 set | 24 | EDM2 `freeend_*`: ours3 with learned log sigma_N (free terminal), same mask | design_edm2.py:61 (free_end), :68-80 (ln replaces LOG_MIN), :217; controls free_end=True |
| `D_S1_xi` | none | S1 set minus grid_coupling + FE | 26 | ours3 + free evaluation offsets xi: EDM2 `mmdxi_*`, `v3xi_*`; CIFAR `f1_*`. xi control evaluates at sigma_k exp(xi_k) | oc_edm2.py:99; oc_edm.py:5, :50; design_edm.py:3 |
| `D_S1_cfg` | none | S1 set + FE | 16 | EDM2 `c5cfg_*`: per-step learned guidance weight w_k | design_edm2.py:65 (cfg_ctl), :93 (cfg_w), :227; oc_edm2.py:88-90 (step_w) |
| `D_S2_fixed_end` | S2_full_history | S2 set + fixed_endpoint | 23 | our own full-history family (`family = full` EDM2 `as_full_*`; `family = dss` in edm_cifar / edm_ffhq_afhq `f2_*`, `ddim_full_mmd_*`): all C[k,j], j<k, sigma_N = 0.002. NOT the official DSS baseline | design_edm2.py:103-105 (full = tril); oc_edm.py:30 (dss = all j) |
| `D_S2_xi` | none | S2 set minus grid_coupling + FE | 14 | CIFAR `f4_*`: full history + xi | design_edm.py:3, :200-203 |
| `T_S2` | S2_full_history | S2 set | 629 | tableau (a, B, tau = a), a_0 fixed (80 EDM; 1e4 flows), a_1..a_N free incl. terminal, B row sums 1 - a_k/a_0: structure arm A4no2, FINAL A/B on EDM2, CIFAR, FFHQ, AFHQ, SiT, FlowDCN, E-analysis controls, sigmaN `epi*`, optimizer ablations (sgd/adam64/lbfgs), toy2d (frozen core.py and src/ `N4_sXXX.json`), `core_checks` | edm2_img512/structure/scripts/structure.py:31 (CONS A4no2 = (1,3)), :3 (c1/c2/c3 definitions), :74-87; structure/README.md "Constraints"; final_ours/edm2/scripts/final_edm2.py:1; final_ours/cifar/scripts/final_pixel.py:1-4; final_ours/flowdcn/README.md:3; toy2d/core.py:73-90 (row sum, a_N free); src/tableau.py:1-8, :35-40 |
| `T_S2_fixed_end` | S2_full_history | S2 set + fixed_endpoint | 102 | A4all (c1+c2+c3), `tc_mmdfix`/`tc_msefix`, SiT `Bmmdfix`/`Bmsefix`, `sigN_a0p*` sweeps (a_N fixed at 0.002, 0.005, 0.01, 0.02, 0.06, 0.1) | structure.py:31, :264-265 (a_n), :490; final_ours/edm2/termcost; controls `constraints = [1,2,3]` or `fixed_endpoint = True` |
| `T_S2_free_start` | none | S2 set, a_0 learned | 18 | FINAL A' (`finAs_*`, arm A4no2s): a_0 free, c1 row sums use the learned a_0 | structure.py:108, :261-262; final_ours/edm2/README.md:11-12 |
| `T_no_exactness` | none | fixed_endpoint + grid_coupling, row sums free | 6 | A4no1 (c2 + c3) | structure.py:31 (A4no1 = (2,3)); see ambiguity A3 |
| `T_no_grid_coupling` | none | exactness + fixed_initial_scale + FE; tau free | 6 | A4no3 (c1 + c2) = S2 + free evaluation times + fixed endpoint | structure.py:31, :102 (lt learned); structure/README.md "A4no3 = ours full + xi" |
| `T_unconstrained` | none | none (a_0 fixed) | 18 | A3 (non-redundant GS tableau), A2, A2o (official GS coordinates) | structure.py:31 (A3 = ()); structure/README.md arms table |
| `T_tied_weights` | none | S2 set but B tied / grid frozen | 54 | E6 arms: a (B = DDIM(a)), b (B = AB3(a)), c (grid frozen): strict subsets of S2 | final_ours/analysis/E6/scripts/submit_E6.py:50; structure.py:91 (bmode, freeze_grid) |
| `V_band3_fixed_end` | none | exactness + fixed_initial_scale + grid_coupling + FE; band on VELOCITIES | 290 | SiT / FlowDCN `ours3`: x_{i+1} = x_i + dt_i sum_{j in {i,i-1,i-2}} w_ij v_j, sum dt = 1 (t_N = 1). The band is on velocity increments, not on denoiser outputs: not S1 (ambiguity A1) | sit_xl2/controlled/scripts/design.py:35-43 (mask), :46-54 (rollout); design2.py:119; flowdcn/scripts/design_fdcn.py:1, :63-71 |
| `V_band3_free_end` | none | as above, t_N learned | 24 | `g1375c4_s_freeend*` | sit_xl2/controlled/scripts/design2.py:25, :48, :207 |
| `V_band3_xi` | none | as `V_band3_fixed_end` minus grid_coupling | 7 | FlowDCN `fdcn_mmdxi_*` etc. (xi_on = True) | flowdcn/scripts/design_fdcn.py:2-3, :66 |
| `V_band2_fixed_end` | none | as `V_band3_fixed_end`, band of 2 velocities | 4 | SiT `ours2_*` (family ours2), `optimal_v1` (x - h((1+c)v - c v_prev), scene-diffusion) | design.py:2, :41; optimal_v1/scripts/optimal_sampler.py:46-50 |
| `V_timesteps_only` / `V_weights_only` | none | Euler weights with learned dt / ours3-velocity weights with uniform dt | 8 / 8 | SiT ablations `tonly`, `wonly` | design.py:2, :39-41, :79 |
| `V_full_fixed_end` | S2_full_history (argued) | S2 set + fixed_endpoint, velocity-increment coordinates | 18 | SiT `family = dss` designed by our code (`dss_N*_dist`, `dssrel_*` = our design initialised from the released DSS). Full history is coordinate independent (a full lower-triangular W with row sums = time increments), so the class equals S2 + fixed_endpoint; equivalence argued from the form, not executed (ambiguity A2) | design.py:41 (dss = all j), :53 |
| `P_S2_velocity` | S2_full_history | S2 set (t_N <= 1 - 1e-6 free) | 28 | parameterization study (SiT): hc / w / data are three coordinates of the same full lower-triangular W (diagonal included), t_{k+1} = t_k + row sum, a_0 -> 1e4 | parameterization/scripts/params.py:1-11, :86-94 (rollout row sum = time), run.py:20 (END) |
| `B_official_learned` | none | not our space | 48 | official DSS / BezierFlow / GS / GAS / LD3 / AMED / GITS outputs (`stage = official_neuralsolver_search`, `dss_fix_search`, `optimizer = Lion`). DSS paper form = full history, but the official code adds free terminal time and a last-two-rows lag mask (FORMULATIONS.md), so it is not mapped to S2 | flowdcn/controlled/controls/dss_*.json (stage field); HANDOFF.md line 121 |
| `B_toy_tableau_readoff` | none | not our space | 52 | toy2d_src / toy2d_generic `*.ctl.json` (gs, dss, bezier, gits, ld3) with evaluation level s != a | src/learned_baselines.py:10 |
| `V_free_euler` | none | no history, steps free, tau free | not a control JSON | free_euler: Euler with independent h_k, tau_k | free_euler/scripts/run.py:1-6 |
| `O_not_a_sampler` | none | n/a | n/a | schedule_v1/v2 (Euler error profiles, equidistributed grids), analytic/ and consolidated/ (analyses of existing controls; analytic Phase A also fits final rows for 2v / 3v / full families), rescored/, pmp probes | schedule_v1/scripts/schedule_test.py:1; analytic/README.md |

Non-tableau, non-control results are classified through their controls: results.jsonl rows `ours_<stem>_N<n>_s<seed>[_ema|_final|_50k|_val10k]`
use `classify_label` on the stem. Guidance, per folder: EDM2 `guid-fid` (net + XS guider, w = 1.40) except `noguid/` (preset `edm2-img512-s-fid`, unguided) and `c5cfg`
(w_k learned); CIFAR/FFHQ/AFHQ unconditional; SiT / FlowDCN `g1375c4` (cfg 1.375 on 4 channels), `g15c3`, `nocfg` as named in the control stems.
Costs seen across the classes (not constraints): cubic `mmd` (DINOv2-B CLS, /768), `mmd_patch`, `mmd_cls`, `mmd_rbf`, `mmd3n` (unscaled), `fd`, `mse`, `mse_mmd`, `l1`, `dino`, `sinkhorn`, `traj`, `adv`; running-cost arms `rc_*`; comparison-space arms `cs_*`.

## 3. Historical S1 versus the experiment arm
Every historical S1 run (`D_S1_fixed_end`) has the fixed endpoint sigma_N = 0.002 (checked on 631 controls; six `mmdlast_N6_*_end035` controls are fixed at 0.035).
`D_S1_free_end` (24 EDM2 controls, `freeend_*`) is the only historical S1 without `fixed_endpoint`, but with a different step parameterization (softmax steps with a learned end) and
xi = 0; it is the closest existing regression target for the free-terminal S1 arm. Historical full-history EDM2 (`as_full_*`) is S2 + `fixed_endpoint`, not S2; the
free-terminal full-history runs are the tableau A4no2 / FINAL controls (`T_S2`). Free- and fixed-endpoint results are never merged.

## 4. Ambiguous cases
- A1. SiT / FlowDCN `ours3` (and `ours2`, `wonly`, `tonly`) restrict history on velocities v_j in flow-time increments; `restricted_denoiser_history` is defined on denoiser outputs.
  Blending D_j is not blending v_j (D_j = x_j + (1-t_j) v_j), so the restriction is not coordinate invariant. They are assigned "not S1-S4" with the exact set above.
  An S1 for flows needs a new run, or the S1 class has to be defined in velocity coordinates by the directive owner.
- A2. `V_full_fixed_end` (SiT `dss_N*_dist`, `dssrel_*`): assigned S2 + fixed_endpoint by an argument on the form; not verified numerically (needs one tableau/velocity conversion check, e.g. src/ velocity_form class once it exists). Grid time is t_k = cumsum(dt), t_N = 1 (fixed).
- A3. `fixed_initial_scale` for A4no1 (row sums free, a_k free): in velocity_form alpha_k generally becomes != 1 once the row sums are free; the table marks it "fixed_initial_scale?". A4no1 is not S3 as defined unless alpha_k = 1 is checked.
- A4. `final_ours/{sit,flowdcn}` start level a_0 = 1e4 (finite, not t_0 = 0 exactly) and a_N initialised at 1e-5; `gate.json` relative error of the init 1e-3 (flow-port gate). They are S2 with the start level fixed at 1e4; the directive's start "x_0 at the first grid time t_0" is satisfied up to that truncation.
- A5. The `family = dss` label inside edm_cifar / edm_ffhq_afhq / edm2 controls names OUR full-history family (DSS-form history), whereas `dss*` controls under sit_xl2/flowdcn `controlled/` with `stage = official_...` are the official baseline. The loader separates them by the `stage` / `optimizer` fields; the label alone is ambiguous.
- A6. `core_checks/*.json` are scoring results (not controls) except `train_sit_N4_s123.json` and `smoke_train.json` (T_S2). `dit_xl2/ours/controls`, `sd15_coco` and `cifar10` hold no our-solver controls (empty or baselines only), so nothing to assign.
- A7. `edm2_img512/pmp/*` and `amogh_list/*` are probes of controls; they take the class of the control they analyse (the stem names it, e.g. `st_A4no2_*` -> T_S2, `as_full_*` -> D_S2_fixed_end).
- A8. Cost-dependent selection (A vs B, best-on-val vs `_ema` vs `_final` iterates) does not change the space; the variant suffix is kept in the stem and ignored by `classify_label`.
- A9. `toy2d/` (frozen) has no control JSONs of a/B under the standard names; it is S2 by code (core.py:73-90) and its outputs are `ctl_*.pt` / result JSONs, not enumerated by the loader.
