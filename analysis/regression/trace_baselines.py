"""CPU check: each traced baseline keeps the exact noise coefficient and reproduces known identities."""
import sys

import numpy as np

sys.path.insert(0, "src")
sys.modules["flash_attn"] = None
import baselines
import tableau

for n in (3, 4, 6, 8):
    for method in ("ab1", "ab2", "ab3", "ab4", "dpmpp2m", "unipc3"):
        baselines.flow_tableau(method, n, 1e4)
    for method in ("euler", "ipndm", "dpmpp2m", "dpmpp3m", "unipc3"):
        baselines.edm_tableau(method, n)
    a, B = baselines.edm_tableau("euler", n)
    assert np.allclose(tableau.ddim(a)[1], B, atol=1e-6)
print("baselines ok")
