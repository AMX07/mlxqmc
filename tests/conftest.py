import os

import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.io import load_weights
from mlxqmc.model import Molecule

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
MOLS = ["h2", "lih", "ch4"]


def fixture_path(name, dtype="f64"):
    return os.path.join(FIXTURE_DIR, f"{name}_{dtype}.npz")


@pytest.fixture(scope="session")
def params():
    return load_weights("weights")


class Case:
    """A molecule fixture: golden arrays + MLX-side inputs."""

    def __init__(self, name):
        self.name = name
        self.data = np.load(fixture_path(name))
        f32_path = fixture_path(name, "f32")
        self.data32 = np.load(f32_path) if os.path.exists(f32_path) else None
        self.mol = Molecule(
            coords=mx.array(self.data["nuc_coords"].astype(np.float32)),
            charges=mx.array(self.data["nuc_charges"].astype(np.float32)),
            n_up=int(self.data["n_up"]),
            n_down=int(self.data["n_down"]),
        )
        self.mol_params = {
            k.split("/", 1)[1]: mx.array(self.data[k].astype(np.float32))
            for k in self.data.files
            if k.startswith("mol_params/")
        }
        self.electrons = self.data["electrons"].astype(np.float32)

    def noise_floor(self, key):
        """max |JAX fp32 - fp64| for a fixture key, or None."""
        if self.data32 is None or key not in self.data32.files:
            return None
        return float(np.abs(self.data32[key] - self.data[key]).max())


_cases = {}


@pytest.fixture(params=MOLS)
def case(request):
    name = request.param
    if not os.path.exists(fixture_path(name)):
        pytest.skip(f"fixture {name}_f64.npz not generated yet")
    if name not in _cases:
        _cases[name] = Case(name)
    return _cases[name]


def gap_stats(got, want):
    """Absolute-gap distribution between MLX output and fp64 golden."""
    gap = np.abs(np.asarray(got, dtype=np.float64) - want)
    return {
        "max": float(gap.max()),
        "mean": float(gap.mean()),
        "p99": float(np.percentile(gap, 99)),
    }
