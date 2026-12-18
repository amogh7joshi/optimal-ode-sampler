"""Directive T 1d table (CPU): profile/*.json (rounds 1 and 2), the full-run gate (gate/) and the GPU-sharing runs -> tracker/
speed_profile.csv. Speedup = current default / config, per step (training) and per FID-50k (eval); current default = the code
before Directive T (SiT: TF32; EDM2: TF32 + EDM2's own fp16 U-Net). Gate: gradient cosine vs fp32 >= 0.99 on the same batch;
max abs diff of the sampler outputs reported. adopted = in backbones.speedup / shooting (FUSED_ADAM, DinoCost.mmd cache)."""
import csv
import json
from pathlib import Path

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/speed")
M = E.parents[2]
DEFAULT = {"sit": "tf32", "edm2": "tf32,edm2fp16"}
ADOPTED = {"sit": "bf16,compile,fusedadam,nosync,cachebank,nodeckpt,fchunk16", "edm2": "bf16,fchunk8"}
NOTES = {"nockpt": "dropped: out of memory (SiT) / 62 GB for 7-9% (EDM2)", "chlast": "dropped: slower", "batch": "dropped: no per-sample gain",
         "compile": "EDM2: dropped (fails under its checkpointing)", "edm2fp16": "EDM2 own fp16: fails the gradient gate (cos 0.92-0.97)",
         "fchunk16": "EDM2: out of memory at 16", "nodeckpt": "EDM2: out of memory"}


def defaults() -> dict:
    """(mode, model, nfe) -> the current-default result, from whichever round measured it."""
    out = {}
    for f in (E / "profile").glob("*.json"):
        if f.name.startswith("share_"):
            continue
        mode = "eval" if "eval" in f.name else "train"
        for r in json.loads(f.read_text())["results"]:
            if "error" not in r and r["config"] == DEFAULT[r["model"]]:
                out[(mode, r["model"], r["nfe"])] = r
    return out


def rows():
    out, dflt = [], defaults()
    for f in sorted((E / "profile").glob("*.json")):
        if f.name.startswith("share_"):
            continue
        d = json.loads(f.read_text())
        mode = "eval" if "eval" in f.name else "train"
        res = [r for r in d["results"] if "error" not in r]
        if not res:
            continue
        model, nfe = res[0]["model"], res[0]["nfe"]
        default = dflt.get((mode, model, nfe))
        for r in d["results"]:
            row = dict(round="2" if f.name.startswith("r2_") else "1", mode=mode, model=r.get("model", model), nfe=r.get("nfe", nfe), config=r["config"])
            if "error" in r:
                row.update(status="failed: " + r["error"].split(":")[0])
                out.append(row)
                continue
            g = r.get("gate") or {}
            if mode == "train":
                row.update(step_ms=r["step_ms"], batch=r["batch"], peak_mem_gb=r["peak_mem_gb"], grad_cosine=g.get("grad_cosine"),
                           max_abs_diff=g.get("max_abs_diff"), gate="pass" if g.get("grad_cosine", 1) >= 0.99 else "FAIL",
                           speedup_vs_default=default["step_ms"] / r["step_ms"] if default else None,
                           **{f"pct_{k}": 100 * v / r["parts_sum_ms"] for k, v in r["parts_ms"].items()})
            else:
                row.update(fid50k_min=r["est_fid50k_min"], max_abs_diff=g.get("max_abs_diff"),
                           speedup_vs_default=default["total_ms_per_1k"] / r["total_ms_per_1k"] if default else None,
                           **{f"pct_{k}": 100 * v / r["total_ms_per_1k"] for k, v in r["ms_per_1k"].items()})
            row["adopted"] = ("reverted except compile (no bf16 on any model)" if model == "sit" else "reverted (no bf16 on any model; precision_check: worse at 600 steps, unresolved at 1500)") if r["config"] == ADOPTED.get(model) else ""
            out.append(row)
    for m in ("sit", "edm2"):
        share = {}
        for k in (1, 2, 3):
            ts = [json.loads(p.read_text())["results"][0].get("step_ms") for p in (E / "profile").glob(f"share_{m}_x{k}_*.json")]
            if ts and all(ts):
                share[k] = sum(ts) / len(ts)
        for k, t in share.items():
            out.append(dict(round="share", mode="train", model=m, nfe=4, config=f"{k} processes on one GPU", step_ms=t,
                            speedup_vs_default=k * share[1] / t, status="throughput vs one process; dropped (no gain)" if k > 1 else ""))
    G = E / "gate"
    old = {m: [json.loads((M / f"results/experiments/endpoint/scores/{m}_N4_s{s}_A1_val10k.json").read_text())["fid"] for s in (123, 124, 125)]
           for m in ("sit", "edm2")}
    for m in ("sit", "edm2"):
        t = G / f"{m}_fast_train_val10k.json"
        if t.exists():
            fid = json.loads(t.read_text())["fid"]
            c = json.loads((G / f"{m}_4steps_mmd_s2_freeendpoint_seed123_fast.json").read_text())
            out.append(dict(round="full-run gate", mode="train", model=m, nfe=4, config=f"adopted defaults, {c['steps']} steps (old run's count)",
                            fid10k=fid, old_fid10k_range=f"{min(old[m]):.2f}-{max(old[m]):.2f}", train_gpu_s=c["timing"]["train_gpu_seconds"],
                            gate="pass" if fid <= max(old[m]) + 0.1 else "FAIL"))
        ref = json.loads((M / f"results/experiments/endpoint/scores/{m}_N4_s123_A1_50k.json").read_text())
        out.append(dict(round="full-run gate", mode="eval", model=m, nfe=4, config="old eval, stored 50k score of the seed-123 control (H100)",
                        fid50k=ref["fid"], fid50k_min=ref["seconds"] / 60))
        for kind in ("fast", "old"):
            p = G / f"{m}_old_control_{kind}_eval_50k.json"
            if p.exists():
                d = json.loads(p.read_text())
                ref = json.loads((M / f"results/experiments/endpoint/scores/{m}_N4_s123_A1_50k.json").read_text())
                out.append(dict(round="full-run gate", mode="eval", model=m, nfe=4, config=f"{kind} eval of the old seed-123 control, FID-50k",
                                fid50k=d["fid"], fid50k_stored=ref["fid"], fid50k_min=d["seconds"] / 60))
    return out


def main():
    rs = rows()
    keys = ["round", "mode", "model", "nfe", "config", "adopted", "gate", "step_ms", "batch", "speedup_vs_default", "fid50k_min", "grad_cosine",
            "max_abs_diff", "peak_mem_gb", "fid10k", "old_fid10k_range", "fid50k", "fid50k_stored", "train_gpu_s", "status",
            "pct_rollout_fwd", "pct_rollout_bwd", "pct_decode_fwd", "pct_decode_bwd", "pct_dino_fwd", "pct_dino_bwd", "pct_mmd", "pct_optimizer",
            "pct_ema", "pct_sync", "pct_generation", "pct_decode", "pct_inception", "pct_dino", "pct_io"]
    (E / "tracker").mkdir(exist_ok=True)
    with open(E / "tracker/speed_profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for r in rs:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(len(rs), "rows")


if __name__ == "__main__":
    main()
