import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synth(tmp_path_factory) -> Path:
    from make_synthetic import make
    out = tmp_path_factory.mktemp("synth")
    make(out, n=60, n_test=3)
    return out
