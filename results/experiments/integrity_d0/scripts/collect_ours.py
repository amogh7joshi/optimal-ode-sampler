"""Part 3 integrity audit: collect every per-seed "ours" FID from the raw control/score files behind the tracker datasets.

Run with cwd = repo root (CPU only, read-only on the repo):
  cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler && /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I /tmp/integrity_d0/scripts/collect_ours.py [OUTDIR]

Writes OUTDIR/part3_entries.json (one record per (tracker row, model, NFE): per-seed FIDs, control file, score file, protocol attributes).
"""
import csv
import json
import statistics as S
import sys
from pathlib import Path

R = Path("results/experiments")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/integrity_d0")
ent = []


def J(p):
    return json.loads(Path(p).read_text())


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ctlp(path, fallback):
    """Existing control path (relative to results/experiments) or an explicit 'untraced' note."""
    return path if (R / path).exists() else f"untraced: {fallback}"


def add(**kw):
    seeds = kw.pop("seeds")
    if not seeds:
        return
    f = [s["fid"] for s in seeds]
    kw["n_seeds"] = len(f)
    kw["mean"] = S.mean(f) if f else None
    kw["sd"] = S.stdev(f) if len(f) > 1 else None
    sig = [s["sigma_N"] for s in seeds if s.get("sigma_N") is not None]
    kw["sigma_N_mean"] = S.mean(sig) if sig else None
    kw["sigma_N_min"] = min(sig) if sig else None
    kw["sigma_N_max"] = max(sig) if sig else None
    kw["steps"] = "/".join(str(s["steps"]) for s in seeds if s.get("steps") is not None)
    kw["seeds"] = seeds
    ent.append(kw)


# ======================= 1. main_benchmark: ours (final_ours) and ours_s1 =======================
for m, folder in (("sit", "final_ours/sit"), ("flowdcn", "final_ours/flowdcn")):
    d = J(R / folder / "results_50k.json")
    for n in (3, 4, 5, 6, 8):
        sd = []
        for s in (123, 124, 125):
            k = f"B_N{n}_s{s}_ema"
            c = J(R / folder / "controls" / f"{k}.json")
            sd.append(dict(seed=s, fid=d[k]["fid"], sigma_N=d[k]["a_N"], steps=c.get("iters"), score=f"{folder}/results_50k.json[{k}]", control=f"{folder}/controls/{k}.json"))
        add(tracker="main_benchmark.csv", row=f"{m}|ours|{n}|fid50k", model=m, nfe=n, arm="ours FINAL B (ema)", family="historical final_flow",
            code="historical final_ours/scripts/final_flow.py (A4no2 tableau, free a_N)", cfg="1.375 (all 4 ch)", endpoint="free", cost="mmd_patch [CLS;mean patch] cubic MMD vs patch bank",
            budget=f"{'1800' if m == 'sit' else '1440'} s wall, mb {32 if m == 'sit' else 16}, EMA 0.95", protocol_key="sit50", seeds=sd, n_eval=50000)

rows = jl(R / "final_ours/edm2/results.jsonl")
for n in (3, 4, 5, 6):
    cand = "finAs" if n == 5 else "finB"
    sd, objs = [], set()
    for s in (123, 124, 125):
        r = [x for x in rows if x["method"] == f"ours_{cand}_N{n}_s{s}_ema_50k"]
        assert len(r) == 1
        r = r[0]
        objs.add(r["objective"])
        sd.append(dict(seed=s, fid=r["fid"], sigma_N=r["sigma_N"], steps=r["iters"], score=f"final_ours/edm2/results.jsonl[{r['method']}]", control=r["control"].split("oc_sampler/")[-1]))
    add(tracker="main_benchmark.csv", row=f"edm2|ours|{n}|fid50k", model="edm2", nfe=n, arm=f"ours FINAL {'A-prime (free a_0)' if n == 5 else 'B'} (ema)", family="historical final_edm2/structure",
        code="historical edm2_img512/structure/scripts/structure.py via final_ours/scripts/final_edm2.py (A4no2" + (", learned a_0" if n == 5 else "") + ")",
        cfg="guid-fid autoguidance w=1.40", endpoint="free", cost="/".join(sorted(objs)), budget="1500 s wall, mb 32, EMA 0.95", protocol_key="edm50", seeds=sd, n_eval=50000)

for m, folder in (("cifar10", "cifar"), ("ffhq", "ffhq"), ("afhqv2", "afhq")):
    rows = jl(R / "final_ours" / folder / "results.jsonl")
    cand = "finA" if m == "cifar10" else "finB"
    for n in (4, 6):
        sd = []
        for s in (123, 124, 125):
            r = [x for x in rows if x["method"] == f"ours_{cand}_N{n}_s{s}_ema_50k"]
            assert len(r) == 1
            r = r[0]
            sd.append(dict(seed=s, fid=r["fid"], sigma_N=r["sigma_N"], steps=r.get("iters"), score=f"final_ours/{folder}/results.jsonl[{r['method']}]", control=r["control"].split("oc_sampler/")[-1]))
        add(tracker="main_benchmark.csv", row=f"{m}|ours|{n}|fid50k", model=m, nfe=n, arm=f"ours FINAL {cand[-1]} (ema)", family="historical final_edm2/structure",
            code="historical final_ours (structure.py A4no2, free a_N)", cfg="unconditional", endpoint="free", cost="mmd (CLS)" if cand == "finA" else "mmd_patch", budget="1500 s wall", protocol_key="pix50", seeds=sd, n_eval=50000)

d = J(R / "sit_xl2/adm_eval/scores_adm_all.json")
for n in (3, 4, 5, 6, 8, 10):
    sd = []
    for s, suf in ((123, ""), (124, "_sd2"), (125, "_sd3")):
        k = f"ctl_g1375c4_s_mmd{suf}_N{n}_cfg1.375ch4"
        if k in d:
            sd.append(dict(seed=s, fid=d[k]["fid"], sigma_N=1e-5, score=f"sit_xl2/adm_eval/scores_adm_all.json[{k}]", control=ctlp(f"sit_xl2/controlled/controls/g1375c4_s_mmd{suf}_N{n}.json", "no such control file")))
    add(tracker="main_benchmark.csv", row=f"sit|ours_s1|{n}|fid50k", model="sit", nfe=n, arm="ours_s1 (S1, fixed endpoint, MMD)", family="historical sit_xl2",
        code="historical sit_xl2 ctl_g1375c4_s_mmd[_sd2|_sd3] (S1)", cfg="1.375 (ch4)", endpoint="fixed (1e-5)", cost="mmd (DINO CLS)", budget="SiT 1800 s", protocol_key="sit50", seeds=sd, n_eval=50000)

d = J(R / "flowdcn/scores_adm.json")
for n in (3, 4, 5, 6, 8, 10):
    k = f"ctl_fdcn_mmd_N{n}_cfg1.375ch4"
    if k in d:
        add(tracker="main_benchmark.csv", row=f"flowdcn|ours_s1|{n}|fid50k", model="flowdcn", nfe=n, arm="ours_s1 (S1, fixed endpoint, MMD, 1 seed)", family="historical flowdcn", code="historical flowdcn ctl_fdcn_mmd (S1)",
            cfg="1.375 (ch4)", endpoint="fixed (1e-5)", cost="mmd (DINO CLS)", budget="FlowDCN 1440 s", protocol_key="sit50", n_eval=50000,
            seeds=[dict(seed=123, fid=d[k]["fid"], sigma_N=1e-5, score=f"flowdcn/scores_adm.json[{k}]", control=ctlp(f"flowdcn/controlled/controls/fdcn_mmd_N{n}.json", "no such control file"))])
    else:
        print("flowdcn key missing", k)

rows = jl(R / "edm2_img512/results.jsonl")
for n in (3, 4, 5, 6, 8, 10):
    sd = []
    for s, nm, ctl in ((123, f"ours_mmd_N{n}", f"mmd_N{n}"), (124, f"ours_mmd_sd2_N{n}", f"mmd_sd2_N{n}"), (125, f"ours_mmd_sd3_N{n}", f"mmd_sd3_N{n}")):
        r = [x for x in rows if x.get("method") == nm and x.get("n") == 50000 and x.get("seeds") == "0-49999"]
        if r:
            sd.append(dict(seed=s, fid=r[0]["fid"], sigma_N=0.002, steps=r[0].get("iters"), score=f"edm2_img512/results.jsonl[{nm}]", control=f"edm2_img512/controls/{ctl}.json"))
    if sd:
        add(tracker="main_benchmark.csv", row=f"edm2|ours_s1|{n}|fid50k", model="edm2", nfe=n, arm="ours_s1 (S1, fixed endpoint, MMD)", family="historical edm2_img512", code="historical edm2_img512 ours_mmd[_sd2|_sd3] (S1)",
            cfg="guid-fid autoguidance w=1.40", endpoint="fixed (0.002)", cost="mmd (DINO CLS)", budget="1500 s wall", protocol_key="edm50", seeds=sd, n_eval=50000)

rows = jl(R / "edm_cifar/results.jsonl")
for n in (3, 4, 5, 6, 8, 10):
    sd = []
    for s, nm in ((123, f"ctl_s_mmd_N{n}"), (124, f"ctl_s_mmd_r2_N{n}"), (125, f"ctl_s_mmd_r3_N{n}")):
        r = [x for x in rows if x.get("method") == nm and x.get("n") == 50000]
        if r:
            sd.append(dict(seed=s, fid=r[0]["fid"], sigma_N=0.002, score=f"edm_cifar/results.jsonl[{nm}]", control=ctlp("edm_cifar/controls/" + nm[4:] + ".json", "no such control file")))
    if sd:
        add(tracker="main_benchmark.csv", row=f"cifar10|ours_s1|{n}|fid50k", model="cifar10", nfe=n, arm="ours_s1 (S1, fixed endpoint, MMD)", family="historical edm_cifar", code="historical edm_cifar ctl_s_mmd[_r2|_r3] (S1)",
            cfg="unconditional", endpoint="fixed (0.002)", cost="mmd (DINO CLS)", budget="1500 s wall", protocol_key="pix50", seeds=sd, n_eval=50000)
rows = jl(R / "edm_ffhq_afhq/results.jsonl")
for m in ("ffhq", "afhqv2"):
    for n in (3, 4, 5, 6, 8, 10):
        r = [x for x in rows if x.get("method") == f"ctl_ddim_mmd_N{n}" and x.get("dataset") == m and x.get("n") == 50000]
        if r:
            add(tracker="main_benchmark.csv", row=f"{m}|ours_s1|{n}|fid50k", model=m, nfe=n, arm="ours_s1 (S1, fixed endpoint, MMD, DDIM init, 1 seed)", family="historical edm_ffhq_afhq", code="historical edm_ffhq_afhq ctl_ddim_mmd (S1)",
                cfg="unconditional", endpoint="fixed (0.002)", cost="mmd (DINO CLS)", budget="1500 s wall", protocol_key="pix50", n_eval=50000,
                seeds=[dict(seed=123, fid=r[0]["fid"], sigma_N=0.002, score=f"edm_ffhq_afhq/results.jsonl[ctl_ddim_mmd_N{n}|{m}]", control=ctlp(f"edm_ffhq_afhq/controls/{'ffhq' if m == 'ffhq' else 'afhqv2'}/ddim_mmd_N{n}.json", "no such control file"))])

# ---- FID-10k (val noise) of the same final_ours controls: selection runs, same protocol as endpoint val10k ----
sel = J(R / "final_ours/sit/selection_resumed.json")["fid10k"]
for n in (3, 4, 5, 6, 8):
    sd = [dict(seed=s, fid=dict(sel)[f"B_N{n}_s{s}_ema"], sigma_N=None, score=f"final_ours/sit/selection_resumed.json[B_N{n}_s{s}_ema]", control=f"final_ours/sit/controls/B_N{n}_s{s}_ema.json") for s in (123, 124, 125) if f"B_N{n}_s{s}_ema" in dict(sel)]
    add(tracker="final_ours selection (cited in main_benchmark_README, not a tracker row)", row=f"sit|B|{n}|fid10k_val", model="sit", nfe=n, arm="ours FINAL B (ema) FID-10k val", family="historical final_flow", code="historical final_ours/scripts/final_flow.py",
        cfg="1.375 (all 4 ch)", endpoint="free", cost="mmd_patch [CLS;mean patch]", budget="1800 s wall", protocol_key="sit10", seeds=sd, n_eval=10000)
rows = jl(R / "final_ours/edm2/results.jsonl")
for n in (3, 4, 5, 6):
    cand = "finAs" if n == 5 else "finB"
    sd, objs = [], set()
    for s in (123, 124, 125):
        r = [x for x in rows if x["method"] == f"ours_{cand}_N{n}_s{s}_ema_val10k"]
        if r:
            objs.add(r[0]["objective"])
            sd.append(dict(seed=s, fid=r[0]["fid"], sigma_N=r[0]["sigma_N"], steps=r[0].get("iters"), score=f"final_ours/edm2/results.jsonl[{r[0]['method']}]", control=r[0]["control"].split("oc_sampler/")[-1]))
    add(tracker="final_ours selection (cited in main_benchmark_README, not a tracker row)", row=f"edm2|{cand}|{n}|fid10k_val", model="edm2", nfe=n, arm=f"ours FINAL {cand} (ema) FID-10k val", family="historical final_edm2/structure", code="historical structure.py via final_edm2.py",
        cfg="guid-fid w=1.40", endpoint="free", cost="/".join(sorted(objs)), budget="1500 s wall", protocol_key="edm10", seeds=sd, n_eval=10000)

# ======================= 2. endpoint study =======================
E = R / "endpoint"
srow = {(r["model"], int(r["nfe"]), int(r["seed"]), r["variant"]): r for r in csv.DictReader(open(E / "rows.csv"))}
for m in ("sit", "edm2"):
    for n in (3, 4, 5, 6, 8, 10, 16, 24, 32):
        for arm, ep in (("A1", "free"), ("A2", "fixed")):
            for tag in ("50k", "val10k", "st600_val10k"):
                if tag == "st600_val10k" and n < 16:
                    continue
                sd = []
                for s in (123, 124, 125):
                    f = E / "scores" / f"{m}_N{n}_s{s}_{arm}_{tag}.json"
                    cn = f"{m}_N{n}_s{s}_{arm}" + ("_st600" if tag.startswith("st600") else "")
                    if f.exists():
                        sc = J(f)
                        c = J(E / "controls" / f"{cn}.json")
                        sg = float(srow[(m, n, s, arm)]["sigma_N"]) if tag != "st600_val10k" else (c["denoiser_form"]["a"][-1] if "denoiser_form" in c else None)
                        sd.append(dict(seed=s, fid=sc["fid"], sigma_N=sg, steps=c.get("steps"), score=f"endpoint/scores/{f.name}", control=f"endpoint/controls/{cn}.json", n_json=sc["n"]))
                if sd:
                    add(tracker="endpoint_summary.csv", row=f"{m}|{n} (fid{'50' if tag == '50k' else '10'}k_{ep})" + ("" if tag != "val10k" or n < 16 else " [wall-clock, not in tracker]") + ("[step-matched 600]" if tag.startswith("st600") else ""), model=m, nfe=n, arm=f"endpoint {arm} ({ep})", family="current src",
                        code="current src/ scripts/train.py --space S2_full_history" + (" --fixed-endpoint" if arm == "A2" else ""), cfg="1.375" if m == "sit" else "guid-fid w=1.4",
                        endpoint="free" if arm == "A1" else f"fixed ({'1e-5' if m == 'sit' else '0.002'})", cost="mmd (src DinoCost = [CLS;mean patch])", budget="step-matched 600 steps" if tag.startswith("st600") else "wall-clock SiT 30 min / EDM2 25 min",
                        protocol_key=("sit" if m == "sit" else "edm") + ("50" if tag == "50k" else "10"), seeds=sd, n_eval=50000 if tag == "50k" else 10000)

# step-matched (st600) val10k rows exist for N16/24/32 only (not compared with anything else here)

# ======================= 3. cfg_ablation =======================
C = R / "cfg_ablation"
col = J(C / "collected.json")
for g in ("1.0", "1.375", "2.0", "3.0"):
    for n in (4, 6):
        for obj in ("mmd", "mse"):
            for ep in ("free", "fixed"):
                sd = []
                for s in (123, 124, 125):
                    k = f"g{g}_N{n}_{obj}_{ep}_s{s}"
                    r = col[k]
                    if g in r["scores"]:
                        sd.append(dict(seed=s, fid=r["scores"][g]["fid"], sigma_N=r.get("sigma_N"), steps=r.get("steps"), score=f"cfg_ablation/scores/{k}_at{g}.json", control=r["control"].replace("results/experiments/", "")))
                if sd:
                    add(tracker="cfg_summary.csv", row=f"{g}|{n}|{obj}|{ep}|eval{g}", model="sit", nfe=n, arm=f"cfg_ablation {obj} {ep} g={g}", family="current src",
                        code="current src/ scripts/train.py --model sit_cfg%s --space S2_full_history%s%s" % (g, " --fixed-endpoint" if ep == "fixed" else "", " --objective mse" if obj == "mse" else ""),
                        cfg=g, endpoint="free" if ep == "free" else "fixed (1e-5)", cost="mmd (src DinoCost)" if obj == "mmd" else "paired MSE", budget="30 min wall", protocol_key="sit50", seeds=sd, n_eval=50000, objective=obj)

# cross-CFG transfer rows of cfg_summary.csv (control trained at g, sampled at ge != g)
for g in ("1.0", "1.375", "2.0", "3.0"):
    for ge in ("1.0", "1.375", "2.0", "3.0"):
        if ge == g:
            continue
        for n in (4, 6):
            for obj in ("mmd", "mse"):
                for ep in ("free", "fixed"):
                    sd = []
                    for s in (123, 124, 125):
                        k = f"g{g}_N{n}_{obj}_{ep}_s{s}"
                        r = col[k]
                        if ge in r["scores"]:
                            sd.append(dict(seed=s, fid=r["scores"][ge]["fid"], sigma_N=r.get("sigma_N"), steps=r.get("steps"), score=f"cfg_ablation/scores/{k}_at{ge}.json", control=r["control"].replace("results/experiments/", "")))
                    if sd:
                        add(tracker="cfg_summary.csv", row=f"{g}|{n}|{obj}|{ep}|eval{ge}", model="sit", nfe=n, arm=f"cfg_ablation TRANSFER {obj} {ep} trained g={g}, sampled g={ge}", family="current src",
                            code="current src/ (control trained at sit_cfg%s) evaluate.py --guidance %s" % (g, ge), cfg=ge, train_cfg=g, endpoint="free" if ep == "free" else "fixed (1e-5)", cost="mmd (src DinoCost)" if obj == "mmd" else "paired MSE",
                            budget="30 min wall", protocol_key="sit50", seeds=sd, n_eval=50000, objective=obj)

# ======================= 4. cost_feature_ablation =======================
def sc_of(c):
    nm = Path(c).stem
    if "/cfg_ablation/" in c:
        return f"cfg_ablation/scores/{nm}_at1.375.json"
    if "/endpoint/" in c:
        return f"endpoint/scores/{nm}_50k.json"
    return f"cost_feature_ablation/scores/{nm}_50k.json"


groups = {}
for r in csv.DictReader(open(R / "cost_feature_ablation/results.csv")):
    groups.setdefault((r["model"], r["part"], r["cost"], r["features"], r["target"], r["endpoint"], int(r["nfe"])), []).append(r)
for (m, part, cost, feat, tgt, ep, n), rs in groups.items():
    sd = [dict(seed=int(r["seed"]), fid=float(r["FID_50k"]), sigma_N=float(r["sigma_N"]) if r["sigma_N"] else None, steps=r["steps"] or None, score=sc_of(r["control"]), control=r["control"].replace("results/experiments/", "")) for r in rs]
    reused = rs[0]["reused"] == "True"
    add(tracker="cost_feature_ablation/tracker_summary.csv", row=f"{m}|{part}|{cost}|{feat}|{tgt}|{ep}|{n}", model=m, nfe=n, arm=f"cost/feature {part}: {cost} {feat} {tgt} {ep}" + (" [REUSED]" if reused else ""),
        family="current src", code="current src/ scripts/train.py --space S2_full_history", cfg="1.375" if m == "sit" else "guid-fid w=1.4", endpoint="free" if ep == "free" else "fixed", cost=f"{cost} / {feat} / target {tgt}",
        budget="wall-clock SiT 30 / EDM2 25 min", protocol_key=("sit" if m == "sit" else "edm") + "50", seeds=sd, n_eval=50000, reused=reused)

# ======================= 5. pixel_gap =======================
PG = R / "pixel_gap"
g2 = {}
for r in csv.DictReader(open(PG / "results.csv")):
    if not r["arm"].startswith("ref:"):
        g2.setdefault((r["dataset"], int(r["nfe"]), r["arm"]), []).append(r)
for (ds, n, arm), rs in g2.items():
    sd = []
    for r in rs:
        s = int(r["seed"])
        cp = PG / "controls" / f"{ds}_{arm}_N{n}_s{s}.json"
        c = J(cp) if cp.exists() else {}
        sd.append(dict(seed=s, fid=float(r["fid50k"]), sigma_N=c["a"][-1] if c.get("a") else None, steps=r["steps"], score=f"pixel_gap/scores/{ds}_{arm}_N{n}_s{s}_50k.json", control=f"pixel_gap/controls/{ds}_{arm}_N{n}_s{s}.json"))
    add(tracker="pixel_gap/tracker_summary.csv", row=f"{ds}|{n}|{arm}", model=ds, nfe=n, arm=f"pixel_gap {arm}" + (" (= 'Ours, current code')" if arm == "base" else ""), family="current src tableau path",
        code=f"worktree pixel-gap/oc scripts/train.py --model {ds} --nfe {n} --steps 5800 (no --space: tableau path)" + (" --afs" if arm == "afs" else ""), cfg="unconditional",
        endpoint="free (a_N learned, init 0.002)", cost=f"{rs[0]['objective']} / {rs[0]['feature_net']}", budget="5800 steps, batch %s" % rs[0]["batch"], protocol_key="pix50", seeds=sd, n_eval=50000, objective=rs[0]["objective"])

RP = PG / "replicate"
for r in csv.DictReader(open(RP / "pixel_table.csv")):
    if r["ours_b4"]:
        sd = []
        for s in (123, 124, 125):
            f = RP / "scores" / f"{r['dataset']}_B4_N{r['nfe']}_s{s}_50k.json"
            if f.exists():
                sd.append(dict(seed=s, fid=J(f)["fid"], sigma_N=None, score=f"pixel_gap/replicate/scores/{f.name}", control=f"pixel_gap/replicate/controls/{r['dataset']}_B4_N{r['nfe']}_s{s}.json"))
        add(tracker="pixel_gap/replicate/pixel_table.csv", row=r["key"] + " (ours_b4)", model=r["dataset"], nfe=int(r["nfe"]), arm="B4 energy DINO+SSL relaxed s/rows/AFS (NOT recipe B)", family="pixel-gap experiment/train_relaxed.py",
            code="experiment/train_relaxed.py --free-s --free-rows --afs --cost energy --features dino_ssl", cfg="unconditional", endpoint="n/a", cost="energy DINO+SSL", budget="5800 steps", protocol_key="pix50", seeds=sd, n_eval=50000, objective="energy")

# ======================= 6. refree meta (single-seed endpoint rows) =======================
refree = {}
for m in ("sit", "edm2"):
    mj = J(R / "refree_cost" / m / "meta.json")
    for k, v in mj["samplers"].items():
        if k.startswith("ours"):
            refree[f"{m}|{k}"] = v
json.dump(dict(entries=ent, refree=refree), open(OUT / "part3_entries.json", "w"), indent=1, default=str)
pass #print(len(ent), "entries")
for k, v in refree.items():
    print("refree", k, v.get("control"), v.get("fid"), v.get("fid_kind"), v.get("endpoint"))
