"""Submits everything for EDM FFHQ-64 / AFHQv2-64 (refs, designs, evals, classical, released learned, merge). Prints all job ids."""
import subprocess

ROOT = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"
F = "edm_ffhq_afhq"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
R = 0.00095
UNIT = 10000
START = 90
CAP = (40 - 2) * 60 / 1.3
NFES = [3, 4, 5, 6, 8, 10]
IDS = []


def wall(sec):
    w = int(1.3 * sec + 120)
    return f"{w // 3600:02d}:{w % 3600 // 60:02d}:00"


def sub(name, time, cmd, dep=None, gpu=True, kind="afterok"):
    log = f"{ROOT}/{F}/logs/{name}.log"
    args = ["sbatch", "--parsable", "-A", "fheide", "--mem=32G", "--cpus-per-task=8", f"--time={time}", f"--job-name={name}", f"--output={log}", f"--error={log}"]
    if gpu:
        args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
    if dep:
        args += [f"--dependency={kind}:{dep}"] + (["--kill-on-invalid-dep=yes"] if kind == "afterok" else [])
    jid = subprocess.check_output(args + ["--wrap", f"cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DS={cmd[0]} && {cmd[1]}"], text=True).strip()
    IDS.append(jid)
    return jid


def units(arm, nfe):
    return [(f"{arm}:{nfe}@{s}+{UNIT}", UNIT * nfe * R) for s in range(0, 50000, UNIT)]


def pack(us):
    jobs, cur, c = [], [], START
    for u, cost in us:
        if cur and c + cost > CAP:
            jobs.append((cur, c))
            cur, c = [], START
        cur.append(u)
        c += cost
    jobs.append((cur, c))
    return jobs


def gen_jobs(ds, tag, us, dep=None):
    ids = []
    for i, (cur, c) in enumerate(pack(us)):
        ids.append(sub(f"{ds}_{tag}{i:02d}", wall(c), (ds, f"{PY} {F}/scripts/shard_gen.py --units {','.join(cur)}"), dep))
    return ids


def cell_jobs(ds, name, cells, est_nfe_pairs):
    ids = []
    for pair in est_nfe_pairs:
        c = sum(50000 * k * R + 300 for k in pair[0]) + START
        body = "; ".join(cells(k) for k in pair[0])
        ids.append(sub(f"{ds}_{name}_{pair[1]}", wall(c), (ds, f"bash -c 'source {F}/scripts/f_lib.sh; {body}'")))
    return ids


for ds in ["ffhq", "afhqv2"]:
    gen = []
    parts = []
    for split, k in [("calib", 1), ("val", 1), ("test", 1), ("bank", 2)]:
        for i in range(k):
            parts.append(sub(f"{ds}_refs_{split}{i}", "00:10:00" if split == "val" else "00:30:00", (ds, f"{PY} {F}/scripts/refs64.py --split {split} --shard {i} --nshards {k}")))
    merge_refs = sub(f"{ds}_refs_merge", "01:05:00", (ds, " && ".join(f"{PY} {F}/scripts/refs64.py --merge {s}" for s in ["calib", "val", "test", "bank"])), ":".join(parts), gpu=False)
    classical = units("edm_heun", 79)
    for solver in ["euler", "ipndm", "dpmpp2m", "dpmpp3m", "unipc3"]:
        for n in NFES:
            classical += units(solver, n)
    for n in NFES:
        classical += [(f"ipndm:{n}:afs@{s}+{UNIT}", UNIT * n * R) for s in range(0, 50000, UNIT)]
    gen += gen_jobs(ds, "cls", classical)
    for n in NFES:
        des = [sub(f"{ds}_design_{obj}_N{n}", "00:37:00", (ds, f"{PY} {F}/scripts/design64.py --name ddim_{obj}_N{n} --n {n} --init ddim --objective {obj} --budget-s 1500"), merge_refs) for obj in ["mse", "mmd"]]
        us = units(f"ctl_ddim_mse_N{n}", n) + units(f"ctl_ddim_mmd_N{n}", n)
        gen += gen_jobs(ds, f"ours_N{n}_", us, ":".join(des))
    gen += cell_jobs(ds, "gs", lambda k: f"gas_cell GS {k}", [([4, 10], "a"), ([6, 8], "b")])
    gen += cell_jobs(ds, "gas", lambda k: f"gas_cell GAS {k}", [([4, 10], "a"), ([6, 8], "b")])
    if ds == "ffhq":
        ex = {3: ("00008-ffhq-3-3-amed-dpm-1-uni1.0-afs", "00012-ffhq-3-3-ipndm-ipndm-2-poly7.0-afs"), 5: ("00009-ffhq-4-5-amed-heun-1-uni1.0-afs", "00013-ffhq-4-5-ipndm-ipndm-2-poly7.0-afs"),
              7: ("00010-ffhq-5-7-amed-heun-1-uni1.0-afs", "00014-ffhq-5-7-ipndm-ipndm-2-poly7.0-afs"), 9: ("00011-ffhq-6-9-amed-heun-1-uni1.0-afs", "00015-ffhq-6-9-ipndm-ipndm-2-poly7.0-afs")}
        gen += cell_jobs(ds, "amed", lambda k: f"amed_cell {ex[k][0]} {k} AMED-Solver", [([3, 9], "a"), ([5, 7], "b")])
        gen += cell_jobs(ds, "amedp", lambda k: f"amed_cell {ex[k][1]} {k} AMED-Plugin-iPNDM", [([3, 9], "a"), ([5, 7], "b")])
    sub(f"{ds}_merge_fid", "02:00:00", (ds, f"{PY} {F}/scripts/merge_fid.py"), ":".join(gen), gpu=False, kind="afterany")
print(" ".join(IDS))
