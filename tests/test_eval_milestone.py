"""P4 acceptance: MLX and JAX-CPU VMC energies agree within combined 2 sigma.

Reads the result JSONs produced by scripts/eval_energy.py and
scripts/eval_reference_jax.py (skipped if either is missing — regenerate
with the commands in the README).
"""
import json
import os

import numpy as np
import pytest


@pytest.mark.parametrize("mol", ["ch4"])
def test_energy_agreement(mol):
    mlx_path, jax_path = f"results_{mol}_mlx.json", f"results_{mol}_jax.json"
    if not (os.path.exists(mlx_path) and os.path.exists(jax_path)):
        pytest.skip("run scripts/eval_energy.py and scripts/eval_reference_jax.py first")
    with open(mlx_path) as f:
        a = json.load(f)
    with open(jax_path) as f:
        b = json.load(f)
    delta = abs(a["energy"] - b["energy"])
    sigma = np.hypot(a["stderr"], b["stderr"])
    print(f"{mol}: MLX {a['energy']:.5f}+-{a['stderr']:.5f}  "
          f"JAX {b['energy']:.5f}+-{b['stderr']:.5f}  "
          f"delta={delta*1e3:.2f} mHa = {delta/sigma:.2f} sigma")
    assert delta <= 2.0 * sigma
    ratio = a["variance"] / b["variance"]
    assert 0.1 <= ratio <= 10.0, "variance should be the same order of magnitude"
