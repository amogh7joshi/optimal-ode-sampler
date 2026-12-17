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
Both paths: --features (dino, vgg16, ssl_r18, inception, clip), --objective energy (energy distance to the bank) / feat_paired
(paired squared feature distance to the teacher sample), --target data (bank of real ImageNet-train images, scripts/make_data_bank.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import control_spaces
import relaxations
import shooting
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
    ap.add_argument("--afs", action="store_true", help="analytical first step (tableau path)")
    ap.add_argument("--relax", default="", help="comma list of conventions freed from the S2 tableau (src/relaxations.py): levels, consistency, x0_scale")
    ap.add_argument("--features", default="dino", help="feature network of the mmd / energy / feat_paired objectives: dino (default), vgg16, ssl_r18, inception, clip")
    ap.add_argument("--target", choices=shooting.TARGETS, default="reference", help="bank: reference (teacher samples, default) or data (real images)")
    ap.add_argument("--checkpoints", default="", help="comma-separated steps at which to also save the running average (tableau path)")
    ap.add_argument("--stop-c", type=float, help="convergence stopping rule (shooting.StopRule): stop when |g| <= c * floor at 3 consecutive "
                                                "checks; --steps is then the safety cap (default 5000); space and --relax paths")
    ap.add_argument("--stop-every", type=int, default=200, help="steps between convergence checks")
    ap.add_argument("--stop-record", default="", help="comma list of larger c whose first trigger also saves the running average (<out>_c<c>.json)")
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--minutes", type=float, help="training time; default per backbone")
    budget.add_argument("--steps", type=int)
    args = ap.parse_args()
    assert args.endpoint is None or (args.fixed_endpoint and args.space == "S2_full_history"), "--endpoint needs S2_full_history --fixed-endpoint"
    backbone = backbones.load(args.model)
    stop, holder = None, {}
    if args.stop_c is not None:
        assert args.minutes is None, "--stop-c replaces the wall-clock budget"
        stem = args.out.removesuffix(".json")

        def snapshot(c, step):  # the running average is loaded in the parameters during a check
            save = holder["save"]
            save(f"{stem}_c{c:g}.json", dict(stop_snapshot=dict(c=c, step=step)))
        stop = shooting.StopRule(args.stop_c, args.stop_every, cap=args.steps or 5000,
                                 record=tuple(float(c) for c in args.stop_record.split(",") if c), on_trigger=snapshot)
        args.steps = None
    if args.batch:
        backbone.train_batch = args.batch
    if args.relax:
        assert args.space is None and not (args.afs or args.fixed_endpoint or args.checkpoints), "--relax: its own path (S2 tableau + freed conventions)"
        free = tuple(args.relax.split(","))
        point = relaxations.RelaxedTableau.euler(backbone, args.nfe, free)
        holder["save"] = lambda path, extra: tableau.save(path, **point.saved(), model=args.model, relaxations=list(free), **extra)
        summary = shooting.optimize(backbone, args.nfe, args.seed, point.groups(shooting.LR_GRID, shooting.LR_WEIGHTS),
                                    lambda z, y, grad=False: point.generate(backbone, z, y, grad), point.progress, args.minutes, args.steps,
                                    args.objective, args.features, target=args.target, stop=stop)
        tableau.save(args.out, **point.saved(), model=args.model, relaxations=list(free), **summary)
    elif args.space is None:
        assert not args.fixed_endpoint, "--fixed-endpoint needs --space S1_restricted_history or S2_full_history"
        stem = args.out.removesuffix(".json")
        save_at = lambda step, a, B: tableau.save(f"{stem}_step{step}.json", a, B, model=args.model, nfe=args.nfe, seed=args.seed, steps=step,  # noqa: E731
                                                  afs=args.afs, features=args.features, objective=args.objective, batch=backbone.train_batch)
        assert args.target == "reference", "--target data: --space path only"
        a, B, summary = shooting.learn(backbone, args.nfe, args.seed, args.minutes, args.steps, args.objective, args.afs, args.features,
                                       tuple(int(k) for k in args.checkpoints.split(",") if k), save_at)
        tableau.save(args.out, a, B, model=args.model, **summary)
    else:
        assert not (args.afs or args.checkpoints or args.objective.startswith("lpips")), "tableau path only"
        point = control_spaces.euler(args.space, backbone, args.nfe, args.fixed_endpoint, endpoint=args.endpoint)
        holder["save"] = lambda path, extra: control_spaces.save(path, point, model=args.model, objective=args.objective, **extra)
        point, summary = shooting.learn_space(backbone, args.nfe, args.seed, args.space, args.minutes, args.steps, args.fixed_endpoint,
                                              args.endpoint, args.objective, args.features, args.target, stop=stop, point=point)
        control_spaces.save(args.out, point, model=args.model, **summary)
    print(args.out, summary)
