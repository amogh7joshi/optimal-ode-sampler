"""Directive J, J3 readout (CPU): S2 and S2 + AFS per NFE and seed, means, gain and z of AFS over S2 (rules.md), blow-ups, learned tau. Prints; collect.py builds the tracker file."""
import json
import statistics as st
from pathlib import Path

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/uncond_autog")
ARMS = dict(s2_freeendpoint="S2", s2_afs="S2 + AFS", fixedafs_firstsum="Ours, final (fixed first step, first sum free)")
KEYS = dict(fid50k="fid", fd_dinov2="fd_dinov2", precision="precision", recall="recall", inception_score="inception_score")
RECIPE = dict(schedule="cosine", beta2=0.99, bank_size=5000, ema=0.99, lr_scale=1.0, clip=False, batch=64)


def run(nfe: int, arm: str, seed: int) -> dict:
    name = f"edm2uncondautog_{nfe}steps_mmd_{arm}_seed{seed}"
    c, s, h = (json.loads((E / p).read_text()) for p in (f"controls/{name}.json", f"scores/{name}_50k.json", f"heldout/{name}.json"))
    assert c["steps"] == 750 and c["seed"] == seed and all(c["recipe"][k] == v for k, v in RECIPE.items()) and s["n"] == 50000 and s["nfe"] == nfe, name
    assert "H100" in c["timing"]["gpu"] and not any(d["code_dirty"] for d in (c, s, h)), name
    out = dict(key=f"{arm}_{nfe}_{seed}", method=ARMS[arm], nfe=nfe, seed=seed, kind="ours", **{k: s[v] for k, v in KEYS.items()}, heldout_mmd=h["heldout_mmd"],
               train_gpu_s=c["timing"]["train_gpu_seconds"], source=f"{name}_50k.json", code_commit=s["code_commit"][:7])
    return out | (dict(tau=c["a"][1]) if arm != "s2_freeendpoint" else {})


def cells() -> dict:
    out = {}
    for nfe in (3, 4, 5, 6):
        for arm in ARMS:
            runs = [run(nfe, arm, s) for s in (123, 124, 125)]
            median = st.median(r["fid50k"] for r in runs)
            for r in runs:
                r["blow_up"] = "yes" if r["fid50k"] > 1.5 * median else ""
            m = dict(key=f"{arm}_{nfe}_mean", method=ARMS[arm], nfe=nfe, seed="mean", kind="ours", n_seeds=3, blow_up=sum(r["blow_up"] == "yes" for r in runs) or "")
            for k in (*KEYS, "heldout_mmd", "train_gpu_s", *(["tau"] if arm != "s2_freeendpoint" else [])):
                m[k], m[k + "_sd"] = st.mean(r[k] for r in runs), st.stdev(r[k] for r in runs)
            if arm != "s2_freeendpoint":  # AFS against S2 (J3); the final sampler against S2 + AFS (J4)
                base = out[nfe, "s2_freeendpoint" if arm == "s2_afs" else "s2_afs"][1]
                for k, sign in dict(fid50k=1, fd_dinov2=1, heldout_mmd=1, precision=-1, recall=-1, inception_score=-1).items():
                    m["gain_" + k] = sign * (base[k] - m[k])
                    m["z_" + k] = m["gain_" + k] / ((base[k + "_sd"] ** 2 + m[k + "_sd"] ** 2) / 3) ** 0.5
            out[nfe, arm] = (runs, m)
    return out


if __name__ == "__main__":
    for (nfe, arm), (runs, m) in cells().items():
        print(f"\nNFE {nfe} {m['method']}  blow-ups {m['blow_up'] or 0}")
        for r in (*runs, m):
            print("  ", r["seed"], " ".join(f"{k}={r[k]:.4g}" + (f"±{r[k + '_sd']:.2g}" if k + "_sd" in r else "") for k in (*KEYS, "heldout_mmd", "train_gpu_s", "tau") if k in r))
        if arm != "s2_freeendpoint":
            print("   vs S2:" if arm == "s2_afs" else "   vs S2 + AFS:", " ".join(f"{k[2:]} {m['gain_' + k[2:]]:+.4g} (z {v:+.1f})" for k, v in m.items() if k.startswith("z_")))
