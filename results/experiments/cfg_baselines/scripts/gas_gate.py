"""GAS-on-SiT gate, the check GS failed on SiT (sit_xl2/grid/gs/scripts/gs_flow.py gate), run through the src adapter.
(1) zero-training GS == official diff-sampler DPM-Solver++(3M) on the GS init grid (rel L2 < 1e-2 and < 0.1 x Euler-vs-DPM3M);
(2) adapter check: DPM3M-32 (GS grid, lower-order final) vs dopri5 teacher samples (original threshold 0.05, relaxed 0.1);
(3) src teacher (UniPC-20) vs dopri5 teacher samples; (4) timing of training iterations.
python gas_gate.py MODEL NFE OUT.json"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/src")
import torch
import backbones, learned_baselines as lb
from provenance import stamp

name, nfe, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
t0 = time.time()
bb = backbones.load(name)
model = lb.Model.of(bb)
m = lb.GAS(bb, nfe, out.with_suffix(".work"))
solvers, sv = lb.official(lb.DIFF / "diff-solvers-main", "solvers", "solver_utils")
solvers.dynamic_thresholding_fn = lambda x0: x0  # as the historical gate: latents are not in [-1,1]
sv.dynamic_thresholding_fn = lambda x0: x0
cal = bb.split("calib_s123")
z, y, ref = cal["noise"][:16], cal["label"][:16], cal["ref"][:16]
rel = lambda a, b: float((a - b).norm() / b.norm())
cfg = m.config
cfg.student_solver_config.loss_config.loss_type = "GS"

def build(n):
    c = type(cfg)(cfg.to_dict()); c.student_solver_config.steps = c.student_solver_config.order = n
    student = m.edm_model(model, c.student_solver_config.t_eps)
    return m.wrappers.GSWrapperLatent(student, c.student_solver_config).to(m.device).eval()

res = dict(model=name, nfe=nfe, guidance=bb.guidance)
with torch.no_grad():
    gs = build(nfe)
    sig = gs.model.sigma(gs.solver.get_time_steps().detach())
    zz = gs.student_sampler_fn(z, condition=y)[0]
    s0 = gs.model.s(gs.solver.get_time_steps()[0])
    d1 = solvers.dpm_pp_sampler(model, z / s0 / sig[0], class_labels=y, num_steps=len(sig), sigma_min=0.002, sigma_max=float(sig[0]), afs=False, t_steps=sig, max_order=3, predict_x0=True, lower_order_final=False)
    eul = solvers.euler_sampler(model, z / s0 / sig[0], class_labels=y, num_steps=len(sig), sigma_min=0.002, sigma_max=float(sig[0]), afs=False, t_steps=sig)
    gs32 = build(32)
    sig32 = gs32.model.sigma(gs32.solver.get_time_steps().detach())
    fine = solvers.dpm_pp_sampler(model, z / gs32.model.s(gs32.solver.get_time_steps()[0]) / sig32[0], class_labels=y, num_steps=len(sig32), sigma_min=0.002, sigma_max=float(sig32[0]), afs=False, t_steps=sig32, max_order=3, predict_x0=True, lower_order_final=True)
    teacher = m.edm_model(model, cfg.teacher_solver_config.t_eps)
    uni = m.algs.uni_pc_sampler(teacher, z, cfg.teacher_solver_config, condition=y)[1]
res.update(rel_gsinit_vs_dpm3m=rel(zz, d1), rel_euler_vs_dpm3m=rel(eul, d1), rel_gsinit_vs_teacher=rel(zz, ref),
           rel_dpm3m32_vs_teacher=rel(fine, ref), rel_unipc20_src_teacher_vs_dopri5=rel(uni, ref), sigmas=sig.tolist(), sigma_range=[float(sig32[-1]), float(sig32[0])])
res["pass_init"] = bool(res["rel_gsinit_vs_dpm3m"] < 1e-2 and res["rel_gsinit_vs_dpm3m"] < 0.1 * res["rel_euler_vs_dpm3m"])
res["pass_adapter_0.05"] = bool(res["rel_dpm3m32_vs_teacher"] < 0.05)
res["pass_adapter_0.1"] = bool(res["rel_dpm3m32_vs_teacher"] < 0.1)
res["pass_historical_v1"] = bool(res["pass_init"] and res["pass_adapter_0.05"])
res["pass_historical_v2"] = bool(res["pass_init"] and res["pass_adapter_0.1"])
import os
os.environ["LB_CHECKPOINT"] = "1"
bs = cfg.dataset.batch_size
cfg.student_solver_config.loss_config.loss_key = "loss_l1_latents"
gs = build(nfe); gs.train()
opt = torch.optim.Adam(gs.parameters(), lr=1e-3)
cal = bb.split("calib_s123"); times = []
torch.cuda.reset_peak_memory_stats()
for it in range(6):
    torch.cuda.synchronize(); a = time.time()
    idx = torch.arange(it * bs, (it + 1) * bs) % 1000
    r = cal["ref"][idx]
    loss = gs.forward(batch=(cal["noise"][idx], r, r, cal["label"][idx]), return_timesteps=True)["loss_total"].mean()
    loss.backward(); opt.step(); opt.zero_grad(); torch.cuda.synchronize(); times.append(time.time() - a)
res.update(batch=bs, s_per_iter=sum(times[1:]) / 5, peak_gib=torch.cuda.max_memory_allocated() / 2**30, n_iters_cfg=cfg.training.n_iters)
torch.cuda.synchronize(); a = time.time()
with torch.no_grad():
    m.algs.uni_pc_sampler(teacher, cal["noise"][:100], cfg.teacher_solver_config, condition=cal["label"][:100])
torch.cuda.synchronize(); res["teacher_s_per_100"] = time.time() - a
res["seconds"] = time.time() - t0
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(stamp(res), indent=1))
print(json.dumps(res), flush=True)
