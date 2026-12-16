"""Run scripts/train_baseline.py with TF32 off (matmul and cuDNN), to separate TF32 round-off from read-off error."""
import runpy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
import backbones

_load = backbones.load


def load(name):
    b = _load(name)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return b


backbones.load = load
sys.argv = ["train_baseline.py"] + sys.argv[1:]
runpy.run_path(str(Path(__file__).resolve().parents[4] / "scripts" / "train_baseline.py"), run_name="__main__")
