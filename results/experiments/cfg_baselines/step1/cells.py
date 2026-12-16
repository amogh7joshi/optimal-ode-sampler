"""The STEP 1 cells: (model, method, nfe, seed, evaluate.py argument string)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GRID = (1.25, 1.375, 1.5, 1.75, 2.0)
NFES = (3, 4, 5, 6, 8)
MODELS = ("sit", "flowdcn")
TRAINING_FREE = dict(euler="ab1", unipc3="unipc3", ab3="ab3")


def cells():
    out = []
    for model in MODELS:
        for method, solver in TRAINING_FREE.items():
            out += [dict(model=model, method=method, nfe=n, seed=0, args=f"--solver {solver} --nfe {n}") for n in NFES]
        for n in (3, 4, 5, 6):
            c = HERE / "controls" / f"{model}_{n}steps_dss_official_seed0.json"
            out.append(dict(model=model, method="dss_official", nfe=n, seed=0, args=f"--control {c}"))
        for n in (5, 6, 8):
            c = HERE / "controls" / f"{model}_{n}steps_dss_released.json"
            out.append(dict(model=model, method="dss_released", nfe=n, seed=0, args=f"--control {c}"))
    for c in out:
        c["name"] = f"{c['model']}_{c['method']}_n{c['nfe']}_s{c['seed']}"
    return out


if __name__ == "__main__":
    print(len(cells()))
