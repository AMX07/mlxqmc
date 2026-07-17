"""P6 acceptance: native MLX mol_params match the JAX-generated cache.

The golden targets are the fp64 mol_params dumped into the fixtures via
return_finetune_params=True; the f32 fixtures provide the JAX-fp32 noise
floor. End-to-end: log|psi| with native mol_params must match the fixture
log|psi| at the same tolerance as the cached-mol_params path.
"""
import mlx.core as mx
import numpy as np

from mlxqmc.model.batched import log_psi_batched
from mlxqmc.model.molparams import compute_mol_params

from conftest import gap_stats

KEYS = [
    "exponents", "se_envelope_up_feature_selector",
    "se_envelope_down_feature_selector", "final_linear_up",
    "final_linear_down", "jastrow_alphas", "nuc_feats",
]


def test_mol_params_parity(case, params):
    got = compute_mol_params(params, case.mol)
    for key in KEYS:
        want = case.data[f"mol_params/{key}"]
        g = np.asarray(got[key], dtype=np.float64)
        assert g.shape == want.shape, (key, g.shape, want.shape)
        stats = gap_stats(g, want)
        floor = case.noise_floor(f"mol_params/{key}")
        scale = max(1.0, np.abs(want).max())
        tol = max(1e-4 * scale, 2 * floor if floor is not None else 0.0)
        print(f"{case.name}/mol_params/{key}: max={stats['max']:.3e} "
              f"mean={stats['mean']:.3e} (tol {tol:.1e}"
              + (f", jax32 floor {floor:.1e})" if floor is not None else ")"))
        assert stats["max"] <= tol, key


def test_end_to_end_native(case, params):
    native = compute_mol_params(params, case.mol)
    r = mx.array(case.electrons)
    sign, log = log_psi_batched(params, case.mol, native, r)
    stats = gap_stats(np.asarray(log), case.data["log_psi"])
    floor = case.noise_floor("log_psi")
    tol = max(1e-4, 2 * floor) if floor is not None else 1e-4
    print(f"{case.name}/log_psi(native mol_params): max={stats['max']:.3e} "
          f"mean={stats['mean']:.3e} (tol {tol:.1e})")
    assert (np.asarray(sign) == case.data["sign"]).all()
    assert stats["max"] <= tol
