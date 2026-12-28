"""Learn an N-step sampler for a frozen backbone.

python scripts/train.py --model sit --nfe 4 --seed 123 --out results/experiments/NAME/N4_s123.json
python scripts/train.py --model sit --nfe 4 --space S3_unrestricted_weights --out results/experiments/NAME/S3_N4_s123.json
python scripts/train.py --model edm2 --nfe 4 --space S2_full_history --fixed-endpoint --out results/experiments/NAME/A2_N4_s123.json
python scripts/train.py --model sit_cfg2.0 --nfe 4 --space S2_full_history --objective mse --out results/experiments/NAME/mse_N4_s123.json

Without --space: the paper solver in its original tableau code, saved as (a, B). With --space: the control space's
parameterization (src/control_spaces.py) through the velocity_form rollout, saved with its space identifier.
--fixed-endpoint: S1 its historical fixed terminal level; S2 the terminal level held at --endpoint (default the backbone's
a_end: EDM2 0.002, SiT 1e-5), every other coordinate learned as in the free arm; saved as constants.fixed_endpoint = value.
--objective mse: paired MSE to the teacher sample of the same noise instead of the MMD (src/shooting.py); the control then
carries objective = "mse" (val_cost_start / val_cost are val MSEs). --model sit_cfg<g>: SiT-XL/2 at guidance g and its teacher data.
Tableau path only: --afs (analytical first step: nfe network calls on nfe + 1 steps), --features (MMD feature network, bank
data/training/<model>/bank_<f>.pt from scripts/make_feature_bank.py), --objective lpips / lpips_mmd (paired LPIPS, GS loss),
--checkpoints K1,K2,... (also write the running average at those steps to <out>_step<K>.json). --batch: training batch size.
--noise THETA0 (tableau path): also learn fresh-noise angles theta from THETA0 (src/tableau.py; stochastic sampler, theta saved).
--recipe-v2: the fixed recipe of the paper runs. Its parts, separately (shooting.Recipe; the defaults are recipe_v1): --lr-scale, --schedule cosine, --beta2, --clip, --ema,
--ema-extra D1,D2 (space path: also write the averages of those decays to <out>_ema<D>.json), --bank-size, --grad-floor.
Both paths: --features (dino, vgg16, ssl_r18, inception, clip, latent), --objective energy (energy distance to the bank) / feat_paired
(paired squared feature distance to the teacher sample), --target data (bank of real ImageNet-train images, scripts/make_data_bank.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import control_spaces
import query_placement
import relaxations
import relaxed_guidance
import shooting
import structured_weights
import tableau

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", required=True, help="control JSON to write")
    ap.add_argument("--space", choices=control_spaces.SPACES, help="control space; default: the original tableau path")
    ap.add_argument("--fixed-endpoint", action="store_true", help="S1: the historical fixed terminal level (regression); S2: a_N held at --endpoint")
    ap.add_argument("--endpoint", type=float, help="S2 --fixed-endpoint: the terminal level sigma_N (default the backbone's a_end)")
    ap.add_argument("--objective", choices=shooting.OBJECTIVES, default="mmd", help="terminal objective (src/shooting.py): mmd (default), mse, log_mse (BNS), energy, feat_paired, lpips, lpips_mmd")
    ap.add_argument("--batch", type=int, help="training batch size (default per backbone)")
    ap.add_argument("--afs", action="store_true", help="analytical first step: nfe network calls on nfe + 1 stages (tableau and --relax paths)")
    ap.add_argument("--relax", default="", help="comma list of conventions freed from the S2 tableau (src/relaxations.py): levels, consistency, x0_scale")
    ap.add_argument("--features", default="dino", help="feature network of the mmd / energy / feat_paired objectives: dino (default), vgg16, ssl_r18, inception, clip, latent (raw latents)")
    ap.add_argument("--target", choices=shooting.TARGETS, default="reference", help="bank: reference (teacher samples, default) or data (real images)")
    ap.add_argument("--relax-guidance", action="store_true", help="S2 with its own conditional / unconditional weight per entry (src/relaxed_guidance.py), from the S2 Euler start with E = 0")
    ap.add_argument("--structured-weights", choices=structured_weights.BASES, help="S2 with one weight copy per latent projection of this basis (src/structured_weights.py), every copy from S2's start")
    ap.add_argument("--noise", type=float, help="tableau path: learn fresh-noise angles theta from this initial value (radians)")
    ap.add_argument("--checkpoints", default="", help="comma-separated steps at which to also save the running average (tableau and space paths)")
    ap.add_argument("--query-place", choices=query_placement.MODES, help="S2 with its first network call moved (src/query_placement.py); fixed needs --query-tau and --query-c")
    ap.add_argument("--query-tau", type=float, help="fixed: noise level of the first call")
    ap.add_argument("--query-c", type=float, default=1.0, help="fixed: scale of the first call's state")
    ap.add_argument("--free-rows", action="store_true", help="--query-place learned: also free every row sum")
    ap.add_argument("--fixed-first-step", choices=("sum_fixed", "sum_free"), help="GENIE's fixed analytical first step inside S2 (query_placement.FixedFirstStep); sum_free: free the weight sum after the first call")
    ap.add_argument("--recipe-v2", action="store_true", help="the fixed training recipe of every paper run (shooting.RECIPE_V2): batch 64 x 750 steps, cosine, beta2 0.99, bank 5,000, EMA 0.99, 1x learning rate")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="factor on both learning rates")
    ap.add_argument("--schedule", choices=("constant", "cosine"), default="constant", help="cosine: 5%% linear warm-up, then cosine decay to 0")
    ap.add_argument("--beta2", type=float, default=0.999, help="Adam beta2")
    ap.add_argument("--clip", action="store_true", help="clip the gradient norm at the median of the run's previous 100 norms")
    ap.add_argument("--ema", type=float, default=shooting.EMA_DECAY, help="decay of the returned running average")
    ap.add_argument("--ema-extra", default="", help="space path: comma-separated further decays, averaged on the same trajectory")
    ap.add_argument("--bank-size", type=int, help="teacher bank size M: the first M rows of bank10k.pt (default: bank.pt, 2,000)")
    ap.add_argument("--grad-floor", action="store_true", help="report the gradient-to-floor ratio at the returned average")
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--minutes", type=float, help="wall-clock budget instead of steps (legacy; not for paper runs)")
    budget.add_argument("--steps", type=int)
    args = ap.parse_args()
    assert not args.recipe_v2 or not (args.batch or args.steps or args.minutes or args.clip or args.bank_size or args.ema_extra or args.lr_scale != 1), "--recipe-v2 fixes the procedure"
    assert args.endpoint is None or (args.fixed_endpoint and args.space == "S2_full_history"), "--endpoint needs S2_full_history --fixed-endpoint"
    backbone = backbones.load(args.model)
    if isinstance(backbone, backbones.ImageBackbone):  # fixed budget for every image model, NFE and solver family
        backbone.train_batch = shooting.BUDGET_BATCH
        if args.minutes is None and args.steps is None:
            args.steps = shooting.BUDGET_STEPS
    checkpoints, stem = tuple(int(k) for k in args.checkpoints.split(",") if k), args.out.removesuffix(".json")
    if args.batch:
        backbone.train_batch = args.batch
    recipe = shooting.Recipe(args.lr_scale, args.schedule, args.beta2, args.clip, args.ema, tuple(float(d) for d in args.ema_extra.split(",") if d),
                             args.bank_size, args.grad_floor)
    if args.recipe_v2:
        backbone.train_batch, args.steps, recipe = shooting.RECIPE_V2_BATCH, shooting.RECIPE_V2_STEPS, shooting.RECIPE_V2
    assert not recipe.ema_extra or args.space, "--ema-extra: --space path only"
    if args.fixed_first_step:
        assert args.space is None and not (args.query_place or args.structured_weights or args.relax_guidance or args.relax or args.afs or args.noise or args.fixed_endpoint or args.checkpoints), "--fixed-first-step: its own path"
        point = query_placement.FixedFirstStep(backbone, args.nfe, args.fixed_first_step == "sum_free")
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, recipe=recipe)
        a, B = (v.detach() for v in point.build())
        tableau.save(args.out, a, B, model=args.model, afs=True, first_step=args.fixed_first_step, **({"dr": point.params["dr"].tolist()} if "dr" in point.params else {}), **summary)
    elif args.query_place:
        assert args.space is None and not (args.structured_weights or args.relax_guidance or args.relax or args.afs or args.noise or args.fixed_endpoint or args.checkpoints), "--query-place: its own path"
        point = query_placement.QueryPlaced.euler(backbone, args.nfe, args.query_place, args.query_tau, args.query_c, args.free_rows)
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, recipe=recipe, project=point.project)
        query_placement.save(args.out, point, model=args.model, **summary)
    elif args.structured_weights:
        assert args.space is None and not (args.relax_guidance or args.relax or args.afs or args.noise or args.fixed_endpoint or args.checkpoints), "--structured-weights: its own path"
        point = structured_weights.S2Structured.euler(backbone, args.nfe, args.structured_weights, tuple(backbone.split("val")["noise"].shape[1:]))
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, recipe=recipe)
        structured_weights.save(args.out, point, model=args.model, **summary)
    elif args.relax_guidance:
        assert args.space is None and not (args.relax or args.afs or args.noise or args.fixed_endpoint or args.checkpoints), "--relax-guidance: its own path"
        point = relaxed_guidance.RelaxedGuidance.euler(backbone, args.nfe)
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, recipe=recipe)
        relaxed_guidance.save(args.out, point, model=args.model, **summary)
    elif args.relax:
        assert args.space is None and not (args.noise or args.fixed_endpoint or args.checkpoints), "--relax: its own path (S2 tableau + freed conventions, optionally --afs)"
        free = tuple(args.relax.split(","))
        point = relaxations.RelaxedTableau.euler(backbone, args.nfe, free, afs=args.afs)
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, recipe=recipe)
        tableau.save(args.out, **point.saved(), model=args.model, relaxations=list(free), **(dict(afs=True) if args.afs else {}), **summary)
    elif args.space is None:
        assert not args.fixed_endpoint, "--fixed-endpoint needs --space S1_restricted_history or S2_full_history"
        save_at = lambda step, a, B: tableau.save(f"{stem}_step{step}.json", a, B, model=args.model, nfe=args.nfe, seed=args.seed, steps=step,  # noqa: E731
                                                  afs=args.afs, features=args.features, objective=args.objective, batch=backbone.train_batch)
        assert args.target == "reference", "--target data: --space path only"
        a, B, summary = shooting.learn(backbone, args.nfe, args.seed, args.minutes, args.steps, args.objective, args.afs, args.features,
                                       checkpoints, save_at, args.noise, recipe)
        tableau.save(args.out, a, B, model=args.model, **summary)
    else:
        assert not (args.afs or args.objective.startswith("lpips") or args.noise is not None), "tableau path only"
        save_at = lambda step, point: control_spaces.save(f"{stem}_step{step}.json", point, model=args.model, nfe=args.nfe, seed=args.seed, steps=step)  # noqa: E731
        save_average = lambda decay, point, summary: control_spaces.save(f"{stem}_ema{decay:g}.json", point, model=args.model, **summary)  # noqa: E731
        point, summary = shooting.learn_space(backbone, args.nfe, args.seed, args.space, args.minutes, args.steps, args.fixed_endpoint,
                                              args.endpoint, args.objective, args.features, args.target, checkpoints, save_at,
                                              recipe, save_average)
        control_spaces.save(args.out, point, model=args.model, **summary)
    print(args.out, summary)
