import os
import sys
from pathlib import Path

# pytest-xdist already runs one process per core
if os.environ.get("PYTEST_XDIST_WORKER"):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs pycolmap or Blender and takes minutes")
