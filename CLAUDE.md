# OC ODE sampler (MAE 546)

Optimal-control learned few-step samplers for frozen diffusion / flow models.

## Layout
| folder | what goes there |
|---|---|
| `src/` | all reusable code: sampler, backbones, objective, shooting loop, baselines, scoring |
| `scripts/` | generic command-line entry points: `train.py`, `evaluate.py`, `train_baseline.py`, `make_toy_data.py` |
| `data/models/` | frozen backbone weights, one folder per model (`toy2d/` holds our trained 2-D teachers). Never code |
| `data/datasets/`, `data/references/` | downloaded datasets; reference statistics per dataset (FID / FD-DINOv2, or W2 point sets for `toy_*`) |
| `data/training/` | teacher samples per model: calib / val / test splits and the feature bank |
| `results/experiments/` | one folder per experiment: logs, scores, controls and any script only that experiment uses |
| `third_party/` | outside repositories |
| `third_party/pot/` | vendored POT (exact W2); put it on `PYTHONPATH` |
| `analysis/`, `analytic/`, `consolidated/`, `page/`, `docs/` | placement still undecided |

## Backbones
- A backbone (`src/backbones.py`) supplies `denoise`, `cost()` (training features + kernel, `src/objective.py`), `scorer()` (`src/metrics.py`) and `outputs()`; training, rollout, baselines and evaluation never look at the modality. New modalities (e.g. 3-D scenes) add a backbone, a cost and a scorer, nothing else.
- `sit_cfg<g>` (g = 1.0 / 1.375 / 2.0 / 3.0): SiT-XL/2 at CFG g with `data/training/sit_cfg<g>` (1.375 reads `data/training/sit`); `evaluate.py --guidance G` scores a control at another CFG. `train.py --objective mse` = paired MSE to the teacher sample; `scripts/analyze_control.py` (`src/analysis.py`) = held-out MMD / MSE, gradient cancellation, excluded-direction and terminal sensitivities, output variance, HF energy.
- Image models subclass `ImageBackbone` (DINO cubic-MMD cost, FID scorer). `toy_<ds>_<flow|diffusion>` are the 2-D toys (Gaussian-MMD cost on points, W2 scorer); their data comes from `scripts/make_toy_data.py`. `tf32` is a per-backbone flag (on for images, off for toys: it stalls their training).
- Learned baselines (`src/learned_baselines.py`, `scripts/train_baseline.py`) run the OFFICIAL code in `third_party/` through adapters (never edit third_party), then read the tableau (a, B, s) off the official sampler and record official-vs-read-off agreement in the control. AMED (per-sample levels) is sampled through its official sampler; AMED needs a U-Net backbone, GAS an image backbone, DSS / BezierFlow a flow backbone. Recipe deviations are listed in the module docstring.

## Metrics
- `scripts/evaluate.py` writes FID, IS (mean, sd over splits of 5,000) and, on the ImageNet models, `clip_score`, `clip_top1`, `clip_top5` to one score JSON from the same samples; per-class CLIP means go to `<out stem>_clip_classes.csv`. `--solver reference` scores the reference solver; `scripts/score_images.py` scores real validation images or packed samples.
- FD-CLIP is not reported anywhere (old numbers stay on disk).

## Running
- Run from this folder with `/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python`, for example `python scripts/train.py --model sit --nfe 4 --out results/experiments/NAME/N4_s123.json`.
- Scripts inside the old experiments (`sit_xl2`, `flowdcn`, `edm2_img512`, `edm_cifar`, `edm_ffhq_afhq`, `cifar10`, `dit_xl2`, `sd15_coco`, `final_ours`) run from `results/experiments/`. `toy2d_src` holds the current toy results through `src/` (ours + official baselines); `toy2d` is the frozen 2-D toy (scripts unchanged, run from `results/experiments/toy2d/`, its sbatch files hold the paths). `schedule_v1`, `schedule_v2` and `optimal_v1` run from `scene-diffusion`, where `results/debug_visualizations/oc_sampler` links to `results/experiments/`.

## Rules
- Recipe B only: A4no2 tableau, mmd_patch cost, free endpoint. No recipe-A work.
- CPU jobs need `-t` of at least 01:05:00. One log per job.
- Never save raw Inception / DINO features; keep scores and small statistics.
- Image sets that must persist are packed losslessly with `src/image_pack.py`. Anything reproducible from control + seed is not kept.
- One-off cleanup scripts are not kept.
- Naming, provenance (`provenance.stamp` in every results writer), registry and glossary rules: docs/CONVENTIONS.md; terms: docs/GLOSSARY.md. Git holds code only; results stay local (.gitignore).
