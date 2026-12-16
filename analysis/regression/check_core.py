"""GPU check: src/ must reproduce the held-out cost of the original controls and train from the same starting cost.

python analysis/regression/check_core.py MODEL CONTROL EXPECTED_COST
"""
import sys

import torch

sys.path.insert(0, "src")
import backbones
import tableau
from objective import Features, mmd2
from shooting import cost, generate

model, control, expected = sys.argv[1], sys.argv[2], float(sys.argv[3])
backbone, features = backbones.load(model), Features()
bank = torch.load(backbone.data / "bank.pt").cuda()
a, B, meta = tableau.load(control)
test = backbone.split("test")
got = cost(backbone, features, bank, a, B, test)
T = tableau.Tableau(*tableau.ddim(backbone.grid(B.shape[1])))
init = cost(backbone, features, bank, *T.build(), backbone.split("val"))
label = None if test["label"] is None else test["label"][:8]
mmd2(features.of_samples(backbone, generate(backbone, *T.build(), test["noise"][:8], label, grad=True), grad=True), bank).backward()
print(f"CHECK {model} held-out cost {got:.5g} expected {expected:.5g} ({got / expected - 1:+.2%}) | init val cost {init:.6g} expected {meta.get('val_init'):.6g} | grad finite {all(bool(p.grad.isfinite().all()) for p in T.params)}")
