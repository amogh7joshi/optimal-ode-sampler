# Glossary of codes, abbreviations and run-name tokens

Purpose: decode anything that appears in a file name, run name, tracker column or report. Plain English, one line per term.
Paths are relative to the repo root; `exp/` = `results/experiments/`. "Still used?": **yes** = appears in current `src/`, in a current tracker dataset (`docs/tracker/`), or in an experiment from 2026-12-14 onward (`endpoint`, `cfg_ablation`, `cost_feature_ablation`, `pixel_gap`, `integrity_d0`, `control_spaces`, `refree_cost`, `second_order`); **archive** = only in older experiments or dispatch notes. A term whose meaning could not be established from code or docs is written "means: unknown (seen in ...)".

Core picture, needed for most rows: a few-step sampler takes N network calls ("NFE" = N). Stage k feeds the network a state built from the starting noise z and the earlier network outputs, then the last state is the image. The sampler's free numbers ("controls") are learned so the images match a slow, accurate reference sampler (the "teacher").

## 1. Control spaces and named constraints (what the learned sampler is allowed to change)
| term | means | where it appears | still used? |
|---|---|---|---|
| S1 (`S1_restricted_history`) | Each step may mix only the 3 most recent network outputs; weights per step sum to 1; endpoint free in the experiment arm | `src/control_spaces.py`, `docs/naming.md`, `docs/control_spaces_math.md`, `docs/cribs/DIRECTIVE_CONTROL_SPACES.md`, tracker `ours_s1` | yes |
| S2 (`S2_full_history`) | Each step may mix all earlier network outputs; weights tied to the ODE row-sum rule; start noise level fixed, every later noise level (incl. the last) learned | same files; `src/tableau.py`; tracker `ours`; `docs/tracker/cfg_summary.csv` column `space` | yes |
| S3 (`S3_unrestricted_weights`) | S2 with the row-sum rule dropped: the weight matrix is fully free, start scale still 1 | `src/control_spaces.py`; `exp/cfg_ablation` (`..._S3_...`), `docs/tracker/cfg_summary.csv` | yes |
| S4 (`S4_unrestricted_causal`) | S3 plus a free scale on the starting state at every step: only "no peeking at future outputs" is required | same | yes |
| nesting U1 ⊆ U2 ⊆ U3 ⊆ U4 | Each space contains the previous one, so a bigger space can never do worse in training cost | `docs/control_spaces_math.md` | yes |
| `constant_velocity_exactness` (legacy c1) | Row sums of the weights equal the time advanced, so a network that predicts a constant is integrated exactly | `src/naming.py`, `docs/naming.md`, `src/velocity_form.py` | yes |
| `fixed_endpoint` (legacy c2) | The final noise level / time is prescribed (0.002 for EDM-type models, t_N = 1 for flows) instead of learned | same | yes |
| `grid_coupling` (legacy c3, "tau = a") | The network is queried at the noise level the state actually carries (evaluation level s = noise coefficient a) | same | yes |
| `fixed_initial_scale` | The starting-noise coefficient alpha_k is 1 at every step | same | yes |
| `restricted_denoiser_history` | The 3-most-recent-outputs rule that defines S1 | same | yes |
| c1 / c2 / c3 | Old names for exactness / fixed endpoint / grid coupling | `exp/edm2_img512/structure/` (arms A4no1-3), `docs/naming.md` | archive |
| `denoiser_form` (legacy "tableau") | Sampler written as (a, B, optional s): noise levels, weights on denoiser outputs, evaluation levels | `src/tableau.py`, `src/velocity_form.py` | yes |
| `velocity_form` | Same sampler written as x_{k+1} = alpha_k x_0 + sum_j W[k,j] v(x_j, t_j) | `src/velocity_form.py`, `docs/control_spaces_math.md` | yes |
| tableau | Old word for denoiser_form; also "tableau read-off" = the (a, B, s) numbers extracted from a baseline | `src/tableau.py`, `src/baselines.py`, `docs/naming_edits.md` | yes |
| `D_*`, `T_*`, `V_*`, `P_*`, `B_*`, `O_*` config ids | Prefix of the class ids returned by `classify_control`: D = EDM-family history samplers, T = tableau, V = flow-velocity, P = parameterization study, B = baseline, O = not a sampler | `src/naming.py`, `docs/naming.md` section 2 | yes |
| `ours3` / `restricted` / `band` | Legacy names for the 3-output-history sampler (S1 on EDM models; a different velocity band on SiT/FlowDCN) | `docs/naming.md`, `exp/sit_xl2`, `exp/flowdcn`, `exp/edm2_img512` | archive |
| `ours2` | Velocity band of width 2 (SiT) | `exp/sit_xl2/controlled/controls/ours2_*` | archive |
| `tonly` / `wonly` | SiT ablations: learn only the step times / only the weights | `exp/sit_xl2/controlled/controls` | archive |
| `dss` (family label inside our controls) | OUR full-history family in DSS form; not the official DSS baseline (decide by the `stage` field) | `docs/naming.md` ambiguity A5 | archive |
| `dssrel` | Our design initialised from the released DSS coefficients | `exp/sit_xl2/controlled/controls/dssrel_*` | archive |
| `dssgrid`, `bezgrid` | Only the time grid taken from DSS / BezierFlow, other controls ours or classical | `exp/sit_xl2/controlled/controls`, `final_ours/analysis/E3` | archive |
| `band3` / `band2` | Velocity-history band of 3 / 2 entries (config ids `V_band3_*`, `V_band2_*`) | `docs/naming.md` | archive |
| `xi` (`mmdxi`, `v3xi`, `f1_*`, `fdcn_mmdxi`) | Learned per-step offset of the evaluation level (network queried at sigma_k exp(xi_k)) | `exp/edm2_img512`, `exp/edm_cifar`, `exp/flowdcn` | archive |
| `lt` | Learned evaluation times in the structure study (arm A4no3) | `exp/edm2_img512/structure/scripts/structure.py` | archive |

## 2. Relaxations (dropping a rule from the sampler)
| term | means | where it appears | still used? |
|---|---|---|---|
| free endpoint | The last noise level a_N (sigma_N) is learned instead of fixed at 0.002 (EDM) or t_N = 1 (flows); the current default | `src/tableau.py` (`end=None`), `src/control_spaces.py`, `docs/cribs/DIRECTIVE_ENDPOINT.md` | yes |
| fixed endpoint | a_N held at a chosen value (`--fixed-endpoint`, `end=SIGMA`) | same; `exp/endpoint` arm A2, `exp/cfg_ablation` `_fixed_` | yes |
| free evaluation levels (s ≠ a) | The network is called at a level s_k different from the noise coefficient a_k of its input; drops `grid_coupling` | `exp/pixel_gap/overnight` (A1 `free_s`), `src/tableau.py` optional `s`, `src/learned_baselines.py` | yes |
| free row sums | The rule sum_j B[k,j] = 1 - a_k/a_0 is dropped (sub-diagonal free) and a_N may be negative; drops exactness | `exp/pixel_gap/overnight` (A2 `free_rows`), worktree `pixel-gap/oc/src/relaxed.py` | yes |
| query placement (`S2_query_placement`, `query_place`) | S2 with its first network call made on c x_0 at a level tau between the start level and the first later level, reached by one call-free step; later steps unchanged; tau = start level, c = 1 is S2 | `src/query_placement.py`, `exp/query_placement` | yes |
| slack (of the row sums) | How much the weights on the network outputs of a step miss S2's row-sum rule; in S2 + AFS it is the weight on the call-free first output | `src/query_placement.py` | yes |
| fixed first step (`--fixed-first-step`) | GENIE's analytical first step inside S2: no call on the first step, the first call at the next grid level on the rescaled noise, later weights as if S2 started there; `sum_free` also frees the weight sum after the first call. S2 + AFS frees that sum in every row | `src/query_placement.py` (`FixedFirstStep`), `exp/query_placement` | yes |
| structured weights (`S2_structured_weights`) | Each scalar solver weight replaced by an operator sum_m u_m P_m on fixed orthogonal latent projections P_m that sum to the identity; every P_m has its own copy of S2's weights, the noise levels are shared; equal copies = S2 | `src/structured_weights.py`, `exp/structured_operators` | yes |
| frequency4 / frequency8 / channel / channel_frequency4 / channel_frequency8 | The projection bases of structured weights: 4 or 8 radial bands of each latent channel's 2-D FFT, one projection per latent channel, and their products | same | yes |
| random subspace control | A random orthogonal split of the latent space with the same ranks as a projection basis: what a basis captures without its structure | `exp/structured_operators/diagnose.py` | yes |
| captured gradient | Squared norm of the operator gradient projected onto a projection basis, estimated from two independent noise batches (zero on average under pure noise) | `exp/structured_operators` | yes |
| signed a_N | Last noise coefficient allowed to be negative (GS / GAS read-offs have a_N < 0) | `relaxed.py` (`END_SCALE = 0.01`), overnight `family` column | yes |
| AFS (analytical first step) | Stage 0 is computed in closed form, u - sigma u / sqrt(1 + sigma^2), instead of a network call, so it costs no NFE | `src/learned_baselines.py` (`afs`), `exp/pixel_gap` arm `afs`, tracker `ipndm_afs`, `amed_*` | yes |
| `firststep` | Scores / sensitivity of replacing the first network step by the analytical one (D0 = lam D_net + (1-lam) D_afs) | `exp/pixel_gap/scores/*_firststep.json`, `gap.md` | yes |
| x0 scale | means: unknown as a phrase (not found in code or docs). Nearest defined ideas: alpha_k (scale on the starting state, free only in S4) and a free start level a_0 (see A') | `docs/control_spaces_math.md`, `docs/cribs/DIRECTIVE_CONTROL_SPACES.md` | yes |
| free start (A', `A4no2s`) | The first noise level a_0 is learned too (log a_0 = log 80 + d0) | `exp/final_ours/edm2/README.md`, `finAs_*` | yes |
| `readoff` | The (a, B, s) numbers of a released solver (GS / GAS) extracted by tracing its official code | `exp/pixel_gap/readoff/`, `src/learned_baselines.py`, tracker group "Released solver read into our family" | yes |
| `s_eq_a` | That read-off with evaluation levels reset to s := a | `exp/pixel_gap/readoff/*_s_eq_a*.json` | yes |
| `rowsum` | That read-off with s := a and weights rescaled to our row-sum rule | `exp/pixel_gap/readoff/*_rowsum*.json` | yes |
| `relaxed` | The family S2 + free s + free rows (+ AFS) trained in the overnight pixel-gap runs | `exp/pixel_gap/overnight` | yes |
| warm start / `init` | Training begins from a saved sampler instead of a plain grid; listed in the `init` column | `exp/pixel_gap/overnight/overnight.csv` | yes |
| `embed()` | Re-expresses a sampler of a smaller space inside a larger one with identical samples | `src/control_spaces.py` | yes |

## 3. Costs (what the sampler is trained to minimise)
| term | means | where it appears | still used? |
|---|---|---|---|
| MMD (`mmd`, cubic kernel) | Distance between two sets of images, measured on DINOv2 features with kernel (x·y/d + 1)^3; no pairing of samples | `src/objective.py`, `--objective mmd` | yes |
| `mmd_cls` / CLS cost (FINAL A, `finA`) | MMD on the DINOv2-B CLS token only (but in `terminal_v2`, T1 `mmd_cls` is the class-aware variant) | `exp/final_ours/*/README.md`, `src/naming.py` | yes (tracker cifar10 ours) |
| `mmd_patch` / patch cost (FINAL B, `finB`) | MMD on [CLS ; mean patch token], each half normalised; the project default ("recipe B") | `CLAUDE.md`, `src/objective.py`, `exp/final_ours` | yes |
| `mmd3n` | Cubic MMD without the /768 scale | `exp/edm2_img512/kernel_fix` (`kf3`) | archive |
| `mmd_rbf` / RBF-MMD (T3, V6) | MMD with a Gaussian kernel, bandwidths 0.5/1/2 x median feature distance | `exp/edm2_img512/terminal_v2`, `variants`; refree `dino_gauss` | archive |
| energy distance (`energy`, A2 of cost study) | Unbiased energy distance on DINOv2 features, unpaired | `src/objective.py`, `src/shooting.py`, `exp/cost_feature_ablation` | yes |
| paired DINOv2 (`feat_paired`, A3) | Squared distance between DINOv2 features of our sample and the teacher sample from the same noise | `src/shooting.py`, `exp/cost_feature_ablation` | yes |
| paired latent MSE (`mse`, A4) | Mean squared error in latent space to the teacher sample from the same noise | `scripts/train.py --objective mse`, `exp/cfg_ablation` | yes |
| BNS loss (`log_mse`, run-name cost `bnsloss`) | The paired loss of BNS (Shaul et al. 2024, Eq. 13): mean over samples of log(per-sample MSE to the teacher sample), i.e. minus PSNR up to constants | `src/shooting.py`, `scripts/train.py --objective log_mse`, `exp/todo_closeout` | yes |
| BNS family | The general non-stationary update x_{k+1} = a_k x_0 + sum_j b_kj u_j with free times: our S4 (not the published BNS algorithm or its preconditioning) | `src/control_spaces.py`, `exp/todo_closeout` | yes |
| `todo_closeout` items C1-C6 (`c1_orth` ... `c6_pixel`) | User-numbered checks that close open TODOs without new methods; each feeds one tracker dataset of the same name | `exp/todo_closeout` | yes |
| `lpips` | Paired perceptual loss (the GS loss) | `src/objective.py` (`PairedLpips`), `exp/pixel_gap` | yes |
| `lpips_mmd` / `lpipsmmd` | LPIPS plus DINOv2 MMD | `src/shooting.py`, `exp/pixel_gap` | yes |
| `mse_mmd` | MSE plus lambda x MMD | `exp/edm_cifar`, `exp/sit_xl2` | archive |
| `l1` | Paired latent L1 error | `exp/edm2_img512`, `exp/edm_cifar` | archive |
| `dino` (as objective) | Paired squared distance of DINOv2 CLS features | `exp/edm2_img512/scripts/design_edm2.py` | archive |
| `dino_mmd` / `dino_rbf` (V8) | Paired DINO term plus cubic / RBF MMD, each divided by its initial value | `design_edm2.py` | archive |
| `fd` (V5, `v5fd`) | Frechet-distance cost on features | `exp/edm2_img512/variants` | archive |
| `sinkhorn` (T2) | Debiased Sinkhorn optimal-transport divergence on DINOv2 features | `exp/edm2_img512/terminal_v2` | archive |
| `traj`, `traj_mmd`, `trajmmdT`, `mmdT`, `mmdR`, `mseadv`, `adv`, `msemmdR` | SiT objective variants (trajectory matching, adversarial, etc.) | `exp/sit_xl2/controlled/controls/obj_*` | archive; exact definitions: unknown (seen there) |
| T1 (class-aware MMD, `mmd_cls` in terminal_v2) | Cubic MMD whose kernel is up-weighted for equal class labels | `exp/edm2_img512/terminal_v2/README.md` | archive |
| T2 / T3 / T4 | Sinkhorn / RBF-MMD / CLS+patch MMD (T4 = `mmd_patch`) | same | archive |
| C5 / C6 / C7 (running costs, `rc_*`) | Extra loss along the path: C5 state-distribution match, C6 model-output match, C7 local error vs a fine solve; `lam` = their weight | `exp/edm2_img512/running_v2/README.md`, `docs/cribs/HANDOFF.md` | archive |
| R1 / R2 / R3 (CIFAR running costs, `b3_r1`, `r1w`, `r2`) | R1 marginal MMD along the path, R2 noise-level cost, R3 sensitivity-weighted R1 | `exp/edm_cifar/scripts/plot_costs.py` | archive |
| `lam` (lambda, running-cost weight; `lam0.1`, `lam1`, `lam10`, `lam100`) | Weight of the added running cost relative to the terminal cost | `exp/edm2_img512/controls/rc_sweep_*`, `sit_xl2/.../lam100_*` | archive |
| paired vs unpaired (`pu_`) | Paired = compares each sample to the teacher sample of the same noise; unpaired = compares distributions | `docs/cribs/CRIB_PAIRED_UNPAIRED.md`, `exp/edm2_img512/controls/pu_*` | archive |
| comparison space (`cs_<space>_<p/u>`) | Feature space used by the cost: `dinob` DINOv2-B, `dinos` / `dinol` smaller / larger DINO, `incep` Inception, `latent`, `pixel`, `rand` random net; `p` paired, `u` unpaired | `exp/edm2_img512/comparison_space/README.md`, `scripts/spaces.py` | archive |
| `uf64` | means: unknown (seen in `cs_pixel_uf64_*`; pixel space has size 64) | `exp/edm2_img512/controls` | archive |
| CIRCULAR | Flag: the training features are the same network that the score metric uses, so the score is biased | `exp/edm2_img512/comparison_space/README.md` | archive |
| `dino_ssl` / `dinossl` (B3) | Features = [DINOv2 CLS+patch ; SimCLR-ResNet18], each block unit norm (CIFAR) | `exp/pixel_gap/overnight`, worktree `src/objective.py` | yes |
| `vgg16` / `oldvgg` | Cost on VGG16 features; `oldvgg` = the earlier pipeline's surviving controls | `exp/pixel_gap`, `exp/final_ours/vggfeat`, `exp/edm_*/vggfeat` | yes |
| `sslr18` | Cost on SimCLR ResNet-18 features (32 px) | `exp/pixel_gap` | yes |
| `inception`, `clip` (features) | Training features from the FID Inception net / CLIP ViT-L/14 | `src/objective.py`, `exp/cost_feature_ablation` | yes |
| `bank` / `bank10k` | The stored teacher-feature set the cost compares against (2000 samples; `bank10k` = 10000) | `data/training/*/bank.pt`, `exp/pixel_gap/overnight` | yes |
| bank_data / `target=data` | Bank built from real images instead of teacher samples | `src/shooting.py` (`bank_file`) | yes |
| reference target vs data target | Train against samples of the slow teacher sampler (reference) vs against real dataset images (data) | `docs/cribs/DIRECTIVE_COST_FEATURE_ABLATION.md`, results column `target` | yes |
| KID | Kernel Inception distance = cubic-kernel MMD on Inception features | `src/objective.py` | yes |
| EMA (`ema`, `_ema`) | Exponential moving average (0.95) of the learned controls; the iterate usually reported | control file names, `exp/final_ours` | yes |
| `final` / `_final` | The last training iterate (vs best-on-validation and `_ema`) | control file names | yes |
| `it<n>` (`_it30`) | Iterate / checkpoint tag; exact meaning of 30: unknown (seen in `*_it30.json`) | `exp/edm2_img512/controls` | archive |
| `mmdlast` | MMD cost, last iterate reported (EDM-family designs) | `exp/edm_ffhq_afhq`, `exp/edm2_img512` | archive |
| `mb<n>` (`mb8`, `mb64cos`, `mb128`) | Minibatch size; `cos` = cosine learning-rate schedule | `exp/final_ours/analysis/E8`, `docs/cribs/HANDOFF.md` | archive |
| `sgd`, `adam64`, `lbfgs`, `Lion` | Optimiser used (ablations; Lion is the DSS official one) | `exp/sit_xl2/final_ours/optim`, `src/learned_baselines.py` | archive |
| `lr0.5` / `lr1` / `lr2` | Learning-rate multiplier | `exp/pixel_gap/overnight`, `exp/parameterization` (`lr0.005` is an absolute value) | yes |

## 4. Families, candidates and arms
| term | means | where it appears | still used? |
|---|---|---|---|
| "ours" | Our S2 sampler with free endpoint, EMA iterate, 3 seeds | `docs/tracker/main_benchmark.csv` `ours` | yes |
| `ours_s1` / `ours_older` | Older restricted-history S1 sampler, fixed endpoint, MMD only | `docs/tracker/main_benchmark_README.md` | yes (tracker) |
| `final_ours` | Folder of the final method runs per model (EDM2, SiT, FlowDCN, CIFAR, FFHQ, AFHQ) plus E-analyses | `exp/final_ours/` | yes (tracker source) |
| FINAL A / `finA` | S2 sampler (arm A4no2) with the CLS MMD cost | `exp/final_ours/*/README.md`, `finA_*` | yes (CIFAR winner) |
| FINAL B / `finB` | Same sampler with the `mmd_patch` cost | same | yes |
| FINAL A' / `finAs` | A with a learned start level a_0 (EDM2 N5, N6) | `exp/final_ours/edm2` | yes |
| A / B (candidate letters) | In final_ours, A = CLS cost, B = CLS+patch cost; the winner is chosen by FID-10k on validation noise. Not the same as the cost-study A1-A4 | `exp/final_ours/*/selection*.json` | yes |
| A' | See FINAL A' | | yes |
| recipe B | Legacy name for S2 + `mmd_patch` + free endpoint | `CLAUDE.md`, `docs/naming.md` | yes |
| B4 (pixel gap) | Best relaxed configuration: relaxed family + AFS + energy cost + bank10k + dino_ssl features | `exp/pixel_gap/overnight`, `replicate/` | yes |
| `Bb` | means: unknown (seen in `exp/pixel_gap/replicate/*_Bb_N4_*` jobs) | `exp/pixel_gap/replicate` | yes |
| `P_B4_*` | Replication runs of B4 (extra seeds / 50k eval); letter P: unknown | `exp/pixel_gap/overnight/sbatch_P_B4_*` | yes |
| `A4no2` (arm) | Structure-study arm = S2: keep exactness + grid coupling, free endpoint | `exp/edm2_img512/structure/`, `src/naming.py` | archive (name) |
| `A4all` | A4no2 plus fixed endpoint (all three constraints) | same | archive |
| `A4no1` / `A4no3` | Drop exactness / drop grid coupling | same | archive |
| `A3`, `A2`, `A2o` (structure arms) | Unconstrained GS-class tableau; GS official coordinates; same with our optimiser | same | archive |
| `A1` (structure arm) | Our full-history family (`as_full_*`) | same | archive |
| `st_<arm>` (`st_A4no2`) | Structure-study control prefix | `exp/edm2_img512/structure/controls` | archive |
| `as_full`, `as_r3` | `as_full` = our full-history EDM2 family (S2 + fixed endpoint); `as_r3`: unknown | `exp/edm2_img512/controls`, `docs/naming.md` | archive |
| `freeend` (V1) | EDM2 S1-style sampler with a learned end | `exp/edm2_img512/controls/freeend_*` | archive |
| V1 ... V8 | Stage-1 variants of the old sampler: V1 free end, V2 free start, V3 xi, V4a CLS+patch, V5 FD cost, V6 RBF, V7 class-aware, V8 dino_mmd | `docs/cribs/HANDOFF.md` lines 186-200, `exp/edm2_img512/variants` | archive |
| `tv_T<n>` | Terminal-variant controls T1-T4 | `exp/edm2_img512/terminal_v2` | archive |
| `c3rbfbank` | RBF cost with a FIFO bank of 20 minibatches (crib item C3) | `exp/edm2_img512/controls`, HANDOFF line 189 | archive |
| `c5cfg` | Per-step learned guidance weight w_k (crib item C5; not the running cost C5) | same | archive |
| `v6rbf`, `v7cls`, `v4a`, `v5fd`, `v3xi`, `kf3`, `msek`, `sd2`, `sd3` | Control prefixes for V6, V7, V4a, V5, V3, kernel-fix 3; `msek`: unknown; `sd2`/`sd3`: unknown | `exp/edm2_img512/controls`, `exp/edm_ffhq_afhq` | archive |
| F1 / F2 / F3 / F4 (CIFAR) | F1 time shift (xi), F2 full history, F3 DPM++3M start, F4 = all three | `exp/edm_cifar/scripts/plot_costs.py` | archive |
| `ddim`, `ddimlsnr`, `dpm2m`, `dpm3m` (init) | Starting grid/weights: DDIM on rho-7 grid, DDIM on log-SNR-uniform grid, DPM-Solver++ 2M / 3M | `exp/edm_cifar`, `exp/edm_ffhq_afhq` | archive |
| `r1`, `r2`, `r3` (CIFAR suffix) | Run / round index of repeated CIFAR designs; also R1-R3 cost names | `exp/edm_cifar/controls/s_mmdlast_r*` | archive; role: unknown |
| `vpadam`, `lm`, `vplm`, `lsw`, `ls`, `b3`, `c_`, `s_` | CIFAR design-script prefixes; meaning not documented: unknown (seen in `exp/edm_cifar/controls`) | `exp/edm_cifar/controls` | archive |
| `E6a` / `E6b` / `E6c` (`BE6*` on SiT) | Which control matters: a = learn grid+endpoint with B = DDIM(a); b = same with B = AB3(a); c = learn B only | `exp/final_ours/analysis/E6/README.md` | archive |
| `sigN_a0p*` | Retrained sweep with a_N fixed at 0.002 / 0.005 / 0.01 / 0.02 / 0.06 / 0.1 (`a0p002` = 0.002) | `exp/final_ours/edm2/sigmaN` | archive |
| `tc_mmdfix`, `tc_msefix`, `tc_mmdfree`, `tc_msefree`, `Bmmdfix`, ... | Terminal-cost study: MMD or MSE cost with fixed or free endpoint (`tc_` EDM2, `B` prefix SiT) | `exp/final_ours/*/termcost` | archive |
| `toy2d`, `toy2d_src`, `toy2d_generic` | Frozen original 2-D toy; current toy results via `src/`; generic toy run | `exp/toy2d*` | toy2d_src yes, others archive |

## 5. Experiment stage labels (the same letter means different things per study)
| term | means | where it appears | still used? |
|---|---|---|---|
| A1 / A2 (endpoint study) | A1 = free endpoint; A2 = endpoint fixed at the conventional value | `docs/cribs/DIRECTIVE_ENDPOINT.md`, `exp/endpoint/controls/*_A1/_A2` | yes |
| A1 / A2 / A3 / A4 (cost/feature study, Part A) | A1 cubic MMD; A2 energy distance; A3 paired DINOv2 distance; A4 paired latent MSE | `docs/cribs/DIRECTIVE_COST_FEATURE_ABLATION.md`, `exp/cost_feature_ablation/results.csv` column `cost` | yes |
| A1-A4 (pixel-gap overnight) | A1 free s from base; A2 + free rows; A3 + AFS; A4 same family started from DPM-Solver++3M | `exp/pixel_gap/overnight/overnight.csv` | yes |
| B1-B4 (pixel gap) | B1 bank of 10k; B2 energy distance; B3 DINO+SimCLR features; B4 all three | same | yes |
| D0 | Integrity checks of the "ours" controls and the final-update convention (report `integrity_report.md`) | `exp/integrity_d0/` | yes |
| D1 | Compare MMD of "our S2 optimum" (a) with released GAS / GS read-offs on 20 test batches | `exp/pixel_gap/overnight/overnight_d1.csv`, worktree `experiment/objective_batches.py` | yes |
| D2 / D2r | Diagnostic: relaxed family started from the GAS read-off (it drifted); `D2r` = rerun with B4 settings | `exp/pixel_gap/overnight`, `replicate/d2_rerun_curve.csv` | yes |
| D3 | Relaxed family started from our own S2 optimum | same | yes |
| D4, D5, D6 | means: unknown (no definition found in docs, cribs or pixel_gap) | | |
| Stage 0 (overnight) | The D1/D2 decision step that chose branch A or B | `exp/pixel_gap/overnight/jobs.txt` | yes |
| Branch A / Branch B | A: relax the family step by step (A1-A4); B: improve cost/features (B1-B4) starting from A4 | same | yes |
| Step 0 (pixel gap) | means: unknown (tracker only defines Steps 1-4) | `exp/pixel_gap/tracker_summary.csv` | |
| Step 1 | First step: add AFS (`afs`) | same | yes |
| Step 2 | Budget and batch: `b256` batch 256; `b32x10` 10x steps; `b256x10` both | same | yes |
| Step 3 | Feature space: `vgg16`, `oldvgg`, `sslr18` | same | yes |
| Step 4 | Pairing and perceptual loss: `lpips`, `lpipsmmd` | same | yes |
| Steps 0-4 (structure / confound cribs) | Unrelated numbered steps of dispatch notes (lemma fix, gates, recipe diffs) | `docs/cribs/CRIB_STRUCTURE_GS.md`, `CRIB_CONFOUND_PROGRAM.md` | archive |
| Exp A / Exp B (endpoint study) | A = learned endpoint vs NFE (arms A1, A2); B = endpoint sweep with an accurate untrained solver (Heun-64 / Euler-250) | `docs/cribs/DIRECTIVE_ENDPOINT.md`, `exp/endpoint/expB.csv` | yes |
| part A / B / C / D (CFG study) | A = numerical vs distributional optimality; B = fixed vs free endpoint; C = cross-CFG transfer; D = spaces S2/S3/S4 | `docs/cribs/DIRECTIVE_CFG_ABLATION.md` | yes |
| Part A / Part B (cost/feature) | A = cost class (features fixed); B = feature space x target (cost = MMD) | `docs/cribs/DIRECTIVE_COST_FEATURE_ABLATION.md`, results column `part` | yes |
| P1-P5 | Pre-stated predictions of the cost/feature study | same | yes |
| E1-E11 (`final_ours/analysis`) | Analyses of the final controls: E1 gradient cancellation; E3 pointwise vs distributional error; E4/E4b endpoint shadow price / sweep; E5 order conditions; E6 which control matters; E7 control transfer between models; E8 minibatch size; E9 guidance transfer; E10/E10b paired distance in Inception / latent space; E11 MSE vs MMD gradient alignment | `exp/final_ours/analysis/E*/README.md` | archive |
| `c0`-`c3` (E4b logs/parts) | Chunk index of a split job (`--chunk i --nchunks k`), not a constraint | `exp/final_ours/analysis/E4b/scripts/sweep.py` | archive |
| `jt`, `jv`, `f10` (E4b) | Held-out J on test, J on val, FID-10k parts | same | archive |
| `fix0p002`, `learned`, `fid10kmin` (E4b) | Endpoint set to 0.002 / the learned value / the FID-10k-best value | same | archive |
| `epi` | Endpoint edit, variant i: trained control with only a_N overwritten, last B row untouched | `exp/final_ours/edm2/sigmaN/scripts/sigmaN.py:57-71`, `exp/integrity_d0` | archive |
| `epii` | Variant ii: a_N overwritten and last B row rescaled to the row-sum rule | same | archive |
| `st600` | Step-matched retrain: trained for exactly 600 optimizer steps instead of the wall-clock budget (endpoint study, NFE 16–32; results/experiments/endpoint/submit_stepmatched.sh) | `exp/endpoint/controls`, `exp/endpoint/scores`, `sign_rigor.md` | yes |
| `conv` | Endpoint-study score at the conventional endpoint | `exp/endpoint/scores/*_conv_*` | yes |
| `hc` / `w` / `data` | Three coordinate systems for the same flow sampler: step-size + coefficients / raw weight matrix / our noise-level coordinates | `exp/parameterization/scripts/params.py` | archive |
| `shard<k>`, `parts` | Piece k of a split evaluation job | `exp/final_ours/analysis/*` | archive |
| `check`, `gate`, `gate.json` | Pre-flight test that a port reproduces the reference sampler before a full run | `exp/final_ours/*/gate.json` | archive |
| `smoke` | Short test run, deleted afterwards | various | archive |

## 6. Suffixes and file-name tokens
| term | means | where it appears | still used? |
|---|---|---|---|
| `_N<n>` | Number of network calls (NFE) | all control / score files | yes |
| `_s<seed>` | Training seed (123 / 124 / 125); not the same as the lower-case level s | all | yes |
| `_50k` | Scored on 50,000 generated images | score files | yes |
| `_val10k` | Scored on 10,000 images from validation noise | score files, `exp/pixel_gap` | yes |
| `_50k_dino` / `_dino` | FD-DINOv2 row of the same 50k run | `exp/final_ours/*/results.jsonl` | yes |
| `_at<g>` (`_at1.375`) | Control trained at one guidance, evaluated at CFG g without retraining | `exp/cfg_ablation/scores` | yes |
| `g<cfg>` (`g1.375`, `g3.0`) | Guidance (CFG) scale of the run | `exp/cfg_ablation`, `src/backbones.py` (`sit_cfg<g>`) | yes |
| `g1375c4` | SiT with CFG 1.375 on 4 latent channels (paper setting) | `exp/sit_xl2/controlled` | archive |
| `g15c3` | means: unknown beyond "a guidance variant of SiT with 3 channels" (seen in `design2.py:114`) | `exp/sit_xl2/controlled/controls/g15c3_*` | archive |
| `nocfg` | No classifier-free guidance | `exp/sit_xl2/controlled`, `E9_guidance` | archive |
| `noguid` | EDM2 without guidance | `exp/edm2_img512/noguid`, `E9_guidance` | archive |
| `guid-fid` | EDM2 guidance preset tuned for FID (weight 1.4) | `exp/edm2_img512`, `final_ours/edm2` | yes |
| `_fixed` / `_free` | Endpoint fixed / free | `exp/cfg_ablation`, `exp/cost_feature_ablation` | yes |
| `_mmd`, `_mse`, `_energy` | Training cost in the name | same | yes |
| `Euler` (file prefix `euler_`) | Untrained Euler baseline in the study | `exp/cost_feature_ablation/scores/euler_*` | yes |
| `reused` | Row reused from an earlier run with an identical protocol | `exp/cost_feature_ablation` | yes |
| `dist` | means: unknown (seen in `ours2_N5_dist`, `dss_N5_dist`) | `exp/sit_xl2/controlled/controls/*_dist` | archive |
| `fid` (suffix in `ours3_N15_fid`) | Design tuned on a FID-style score; exact meaning: unknown | `exp/sit_xl2/controlled/controls` | archive |
| `pergrad`, `jgrad`, `grads` | Per-sample / held-out gradient dumps for the cancellation analyses | `exp/final_ours/analysis` | archive |
| `.ctl.json` / `ctl_*` | Control file of a toy or baseline; `ctl_<name>` also names an arm in older generation scripts | `exp/toy2d_src`, `exp/sit_xl2` | yes |
| `.work` | Work folder of a read-off (contents not inspected) | `exp/pixel_gap/readoff/*.work` | yes |
| `a_N` suffixes `a0p01` | Decimal written with `p`: 0.01 | `sigN_*` | archive |
| `jobs.txt`, `sbatch_*` | Job id lists and submission scripts of a study | each experiment | yes |

## 7. Symbols
| term | means | where it appears | still used? |
|---|---|---|---|
| a_k | Noise-level coefficient on z in the state at stage k (state u_k = a_k z + sum_j B[k,j] D_j) | `src/tableau.py` docstring | yes |
| a_0 | Start noise level (80 for EDM-type, 1e4 for flows); fixed except in A' | same | yes |
| a_N, sigma_N, t_N | Last noise level; sigma_N is the same in sigma units; flow time t_N = 1/(1+sigma_N) | `docs/cribs/DIRECTIVE_ENDPOINT.md` | yes |
| N | Number of steps = network calls (NFE) | everywhere | yes |
| B[k,j] | Weight of network output D_j in the state at stage k | `src/tableau.py` | yes |
| C[k,j] | Weights in the S1 / EDM-family DDIM form (sum to 1) | `docs/naming.md` | archive |
| W[k,j] | Cumulative weight of velocity v_j in step k (velocity_form) | `src/velocity_form.py` | yes |
| s (s_k) | Evaluation level: the noise level at which stage k calls the network | `src/tableau.py`, `src/learned_baselines.py` | yes |
| tau (tau_k) | Older name for the evaluation level s_k (`tau = a` = grid coupling) | `docs/naming.md`, structure study | archive |
| t, t_k | Flow time, t = 1/(1+sigma); also the evaluation time of velocity_form | `src/velocity_form.py` | yes |
| alpha_k | Scale on the starting state x_0 in step k; alpha = 1 is `fixed_initial_scale` | `docs/cribs/DIRECTIVE_CONTROL_SPACES.md` | yes |
| alpha (flows) | Signal coefficient in x_t = alpha x_clean + sigma noise (distinct use) | `docs/cribs/FORMULATIONS.md` | archive |
| lambda | (1) running-cost weight (`lam`); (2) log-SNR-like time coordinate, lambda = alpha/sigma in FORMULATIONS (named there); (3) mixing weight of first-step sensitivity, D0 = lam D_net + (1-lam) D_afs; (4) Lagrange multipliers lambda_i in the structure study | `docs/cribs/FORMULATIONS.md:63`, `exp/edm2_img512/structure/README.md`, `exp/pixel_gap/gap.md` | yes |
| u, u_k | Sampler state in EDM-type coordinates | `src/tableau.py` | yes |
| x_t, x_k | State in flow / velocity coordinates | `src/velocity_form.py` | yes |
| z | Starting noise | everywhere | yes |
| D, D_k | Network's denoised output at stage k | `src/tableau.py` | yes |
| v | Network velocity v = (D - x)/(1 - t) | `docs/cribs/DIRECTIVE_CONTROL_SPACES.md` | yes |
| r_k | Step ratio sigma_{k+1}/sigma_k in DDIM form | same | yes |
| J | Training cost value; "held-out J" = that cost on 1000 test noises in float64 | `exp/endpoint`, `final_ours/analysis` | yes |
| dJ/dt_N, dJ/dsigma_N, `nu` | Sensitivity of the cost to the endpoint (shadow price) | `exp/endpoint`, `E4`, `E4b` | yes |
| `grad_log_a`, `grad_B`, `grad_log_s`, `grad_end` | Gradient norms on those control groups in the overnight log | `exp/pixel_gap/overnight/overnight.csv` | yes |
| `gap to GAS`, `share closed` | FID(arm) - FID(GAS released); share = (gap of base - gap of arm) / gap of base | `exp/pixel_gap/gap.md`, `tracker_summary.csv` | yes |
| `held`, `heldout_cost`, `heldout_MMD` | Held-out value of the training cost / of cubic MMD | `exp/cost_feature_ablation` | yes |
| `gpu_min`, `train_GPU_min` | Training GPU minutes | results CSVs | yes |
| `free_minus_fixed` | FID with free endpoint minus FID with fixed endpoint | `exp/cost_feature_ablation/tracker_summary.csv` | yes |
| `contamination` | Flag that the training features are the scoring network (FID with Inception, FD-DINOv2 with DINOv2) | same | yes |
| `ratio`, `cos` (E1) | Gradient-cancellation ratio (norm of summed per-sample gradients over sum of their norms); median pairwise cosine | `final_ours/analysis/E1` | archive |

## 8. Protocol and scoring terms
| term | means | where it appears | still used? |
|---|---|---|---|
| FID-10k val | FID on 10,000 images generated from validation noise (seeds 9,000,000+); used for selection | `exp/final_ours/*/README.md`, `exp/search` | yes |
| FID-50k | FID on 50,000 images, noise seeds 0-49,999; the reported number | tracker `fid50k` | yes |
| FD-DINOv2 | Frechet distance on DINOv2 features (alternative to FID) | tracker `fd_dinov2_50k` | yes |
| ADM protocol | Scoring with the OpenAI ADM evaluator and its reference statistics (SiT / FlowDCN) | `docs/cribs/SUMMARY_FOR_AGENT.md`, `exp/sit_xl2/adm_eval` | yes |
| sFID, IS | Spatial FID and Inception Score; both stored in SiT 50k score files (`fid`, `sfid`, `IS`, `n`, `a_N`) | `exp/final_ours/sit/results_50k.json` | yes |
| precision / recall (k=5) | Sample-quality precision and recall; appears only in the E10 analysis, not in score files | `exp/final_ours/analysis/E10` | archive |
| held-out J | Training cost evaluated on test noise not used in training | endpoint / cost studies | yes |
| test noise / val noise / calib split | Noise draws kept apart: calib = training noises (seeds 123-125), val = best-iterate selection, test = held-out measurement | `data/training/`, `src/shooting.py` | yes |
| bank | Stored teacher features (2000) the MMD compares to | `data/training/*/bank.pt` | yes |
| gradient-to-floor ratio (`grad_floor`) | Norm of the training-cost gradient on 256 held-out noises divided by the norm pure sampling noise would give (8 parts); about 1 = no gradient left to follow | `src/shooting.py` (`gradient_to_floor`), tracker `hparam_screen` | yes |
| training recipe (`recipe`) | The training procedure around the cost: batch size, learning-rate factor and schedule, Adam beta2, clipping, EMA decay, bank size | `src/shooting.py` (`Recipe`), `exp/hparam_tuning` | yes |
| recipe_v2 | The fixed training recipe of the paper runs from Directive F on: batch 64 x 750 steps, warm-up + cosine, Adam beta2 0.99, teacher bank 5,000, EMA 0.99, one learning rate for every arm | `src/shooting.py` (`RECIPE_V2`), `exp/recipe_v2` | yes |
| recipe_v1 | The earlier recipe: batch 32 x 1,500 steps (or a wall-clock budget), constant rate, beta2 0.999, bank 2,000, EMA 0.95 | `exp/converged_reruns` and older | yes |
| clip (median clipping) | A gradient longer than the median of the run's last 100 gradient norms is shortened to that median | `src/shooting.py` (`clip_to_median`) | yes |
| `bank10k.pt`, `bank_heldout.pt` (SiT) | Teacher bank of 10,000 (first 2,000 = `bank.pt`); separate 2,000 teacher samples that no run trains on, for validation | `data/training/sit`, `exp/hparam_tuning/make_bank10k.py` | yes |
| feature bank | Same, per feature network (`bank_<features>.pt`) | `src/shooting.py` | yes |
| teacher | The slow accurate sampler (Heun 64 steps for EDM2, Euler 250 / Heun for flows, UniPC for GS-family) | `exp/edm2_img512`, `scripts/make_teacher_data.py` | yes |
| `ref` / reference solver | Teacher samples from the same noise | `data/training/*/` | yes |
| `refs_ours`, `refs_gas`, ... | Reference / calib sets per method family (`refs_ours`: ours; `refs_gas`: GAS's teacher) | `exp/edm2_img512/refs_*` | archive |
| NFE | Number of network function evaluations | everywhere | yes |
| 3 seeds / n_seeds | Calibration seeds 123, 124, 125; mean and sample sd reported | trackers | yes |
| `status` | Tracker cell state: done, failed, not_applicable, not_released, not_run | `docs/tracker/main_benchmark.csv` | yes |
| `training_free` / `learned_baseline` / `ours` / `ours_older` | Tracker method groups | same | yes |
| W2, SW2, `floor_w2` | Exact / sliced Wasserstein-2 to true data for the 2-D toys; floor = same measured between two fresh data samples | `docs/tracker/toy_w2.csv` | yes |
| `spearman`, `floor_ratio`, kernels `dino_cubic` / `dino_gauss` / `latent_gauss` | Reference-free cost check: rank correlation of the cost with FID per sigma; kernel used | `docs/tracker/refree_pass.csv`, `exp/refree_cost` | yes |
| equal budget / full recipe / reduced / released / retrained | Baseline trained for our 25 GPU-min / its official full recipe / a shortened one / its released coefficients / retrained by us | `docs/tracker/main_benchmark.csv` method labels | yes |
| `gate` | Pre-run reproduction check | see section 5 | archive |

## 9. Models and backbones
| term | means | where it appears | still used? |
|---|---|---|---|
| SiT-XL/2 (`sit`, `sit_cfg<g>`) | ImageNet-256 flow model in latent space; CFG g = 1.0 / 1.375 / 2.0 / 3.0 | `src/backbones.py`, `CLAUDE.md` | yes |
| FlowDCN (`flowdcn`, `fdcn`) | ImageNet-256 flow model (FlowDCN-XL) | `exp/flowdcn`, tracker | yes |
| EDM2-S (`edm2`, `edm2_img512`) | EDM2 small, ImageNet-512 latent diffusion | `exp/edm2_img512`, tracker | yes |
| EDM (`cifar10`, `ffhq`, `afhqv2`; `edm_cifar`, `edm_ffhq_afhq`) | Pixel-space EDM models on CIFAR-10 (32 px), FFHQ and AFHQv2 (64 px), unconditional | tracker, `exp/pixel_gap` | yes |
| DiT-XL/2 (`dit_xl2`) | Diffusion transformer, ImageNet-256 | `exp/dit_xl2` | archive |
| SD1.5 / COCO (`sd15_coco`) | Stable Diffusion 1.5 on COCO; no results kept | `exp/sd15_coco` | archive |
| `toy_<ds>_flow` / `toy_<ds>_diffusion` | 2-D toy data (`moons`, `checkerboard`, `eight_gaussians`, `two_spirals`) with a trained flow or diffusion teacher | `src/backbones.py`, `scripts/make_toy_data.py`, tracker toy_w2 | yes |
| DINOv2-B/14 | Feature network behind the MMD cost | `src/objective.py` | yes |
| VAE decode | EDM2 / SiT latents are decoded to images before scoring features | `src/backbones.py` | yes |
| rho-7 grid | EDM noise-level spacing (rho = 7), default start grid | `src/baselines.py` | yes |

## 10. Baselines and classical solvers (names in tracker rows and files)
| term | means | where it appears | still used? |
|---|---|---|---|
| Euler | First-order solver, one network call per step | tracker `euler` | yes |
| Heun | Second-order two-call solver; used as the teacher | `src/tableau.py` `heun` | yes |
| AB1-AB4 (`ab1`..`ab4`) | Adams-Bashforth solvers of order 1-4 on flow time | `src/baselines.py`, tracker `ab2`, `ab3` | yes |
| iPNDM (`ipndm`) | Improved pseudo-linear multistep (Adams-style) diffusion solver | `src/baselines.py`, tracker | yes |
| DPM-Solver++ 2M / 3M (`dpmpp2m`, `dpmpp3m`) | Training-free 2nd / 3rd-order multistep solvers | `src/baselines.py`, tracker, pixel_gap A4 | yes |
| UniPC (`unipc3`) | Training-free predictor-corrector solver, order 3 | same | yes |
| GS | Learned "generalized solver" (GAS code): per-step coefficients trained with paired LPIPS-style loss | `src/learned_baselines.py`, `third_party/GAS`, tracker `gs*` | yes |
| GAS | GS plus an adversarial (R3GAN) loss | same | yes |
| LD3 | Learned time grids (including a second evaluation grid) trained against a teacher (`third_party/LD3`) | `src/learned_baselines.py`, tracker `ld3*` | yes |
| GITS | Time schedule searched by dynamic programming over an iPNDM teacher | `third_party/diff-sampler/gits-main`, tracker `gits` | yes |
| AMED (`amed_solver`, `amed_plugin`) | Predicts an extra mid-step level per sample from U-Net features; no shared tableau | `third_party/diff-sampler/amed-solver-main`, tracker | yes |
| DSS | Learned full-history weights and times for flow models (NeuralSolver code) | `third_party/NeuralSolver`, tracker `dss_*` | yes |
| DDSS | A prior learned-solver method; the cost/feature study's "Inception features x real-data target" cell is its closest analogue | `docs/cribs/DIRECTIVE_COST_FEATURE_ABLATION.md`, `LIT_DSS_DDSS_GAS.md` | archive |
| BezierFlow (`bez`, `bezierflow`) | Learned Bezier-curve time schedule for flow models | `third_party/BezierFlow`, tracker | yes |
| DPM-Solver-v3 (`dpmsolver_v3`) | Released-coefficient solver (official coefficients used as given) | tracker row, `third_party/DPM-Solver-v3` | yes |
| EMS | means: unknown (appears only in the tracker label "released EMS" of DPM-Solver-v3) | tracker `dpmsolver_v3` | yes |
| GENIE | Source of the analytical first step | `src/tableau.py` docstring (worktree) | yes |
| Adams form / `adams` | History-weighted update used in the older EDM2 designs | `exp/edm2_img512/scripts/design_edm2.py` | archive |
| `ipndm_afs` | iPNDM with AFS (training-free pixel reference) | tracker, pixel_gap `ref_iPNDM_AFS` | yes |
| `ref_GAS`, `ref_GS`, `ref_GS_port`, `ref_ours_FINAL` | Pixel-gap reference rows: released GAS / GS, our port of GS, earlier benchmark "ours" | `exp/pixel_gap/tracker_summary.csv` | yes |
| coupling gap (`delta_hat`) | Paired squared error minus squared W2 between sampler and teacher outputs: the extra cost of pairing samples by the same noise, never negative; its estimate from independent sets is biased down | `exp/coupling_gap`, tracker `coupling_gap` | yes |
| re-matching gain (`shared_gap`, `rematch_gain`) | How much exact OT lowers the paired cost on samples from the same noise; 0 in every sample if the pairing is optimal, a lower bound on the coupling gap in expectation | `exp/coupling_gap` | yes |
