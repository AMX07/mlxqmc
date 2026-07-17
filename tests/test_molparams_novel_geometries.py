"""P6: native mol_params generalize to geometries with NO fixture.

The three main fixtures could in principle hide geometry-specific luck;
this compares against one-off fp64 JAX references for a stretched H2
(R=1.8 a0) and a distorted CH4 (bonds +15%/-10%), generated without any
fixture machinery.
"""
import os

import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.model.molparams import compute_mol_params
from mlxqmc.model.wavefunction import Molecule

PATH = "tests/fixtures/novel_geometries_molparams_f64.npz"
KEYS = [
    "exponents", "se_envelope_up_feature_selector",
    "se_envelope_down_feature_selector", "final_linear_up",
    "final_linear_down", "jastrow_alphas", "nuc_feats",
]


@pytest.mark.parametrize("geom", ["h2_stretched", "ch4_distorted"])
def test_novel_geometry_parity(geom, params):
    if not os.path.exists(PATH):
        pytest.skip("generate novel-geometry references first (see docstring)")
    data = np.load(PATH)
    coords = data[f"{geom}/coords"]
    charges = data[f"{geom}/charges"]
    n_elec = int(charges.sum())
    mol = Molecule(coords=mx.array(coords.astype(np.float32)),
                   charges=mx.array(charges.astype(np.float32)),
                   n_up=(n_elec + 1) // 2, n_down=n_elec // 2)
    got = compute_mol_params(params, mol)
    for key in KEYS:
        want = data[f"{geom}/{key}"]
        g = np.asarray(got[key], dtype=np.float64)
        assert g.shape == want.shape, (key, g.shape, want.shape)
        gap = np.abs(g - want).max()
        scale = max(1.0, np.abs(want).max())
        print(f"{geom}/{key}: max={gap:.3e} (scale {scale:.1f})")
        assert gap <= 1e-4 * scale, key
