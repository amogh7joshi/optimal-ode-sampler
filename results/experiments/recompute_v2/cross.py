"""Recompute items 2 and 3 (rules.md): the todo_closeout C1 (gradients of both costs at both optima) and C3 (output spectra) scripts, unchanged, on the recipe_v2
samplers of SiT NFE 4. c3_controls/ holds links that give the recipe_v2 controls the file names those scripts expect.
python cross.py c1 (CPU, after analyze_control.py)   |   python cross.py c3 (GPU)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "todo_closeout"))
OUT = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/recompute_v2")
if sys.argv[1] == "c1":
    import c1_orthogonality as script
    script.SRC = "results/experiments/recompute_v2/analysis/g1.375_N4_{arm}_s{seed}.json"
else:
    import c3_noisy_blurry as script
    script.CTL = OUT / "c3_controls"
script.OUT = OUT
script.main()
