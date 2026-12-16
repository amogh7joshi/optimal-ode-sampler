"""design_edm.py (CIFAR code) on the 64x64 dataset selected by DS."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffq  # noqa: E402

runpy.run_path(str(ffq.CIFAR_E / "scripts/design_edm.py"), run_name="__main__")
