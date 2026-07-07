"""Batched value forward parity vs the fixtures (all 64 configs at once)."""
import mlx.core as mx
import numpy as np

from mlxqmc.model.batched import log_psi_batched

from conftest import gap_stats


def test_log_psi_batched(case, params):
    r = mx.array(case.electrons)
    sign, log = log_psi_batched(params, case.mol, case.mol_params, r)
    stats = gap_stats(np.asarray(log), case.data["log_psi"])
    floor = case.noise_floor("log_psi")
    tol = max(1e-4, 2 * floor) if floor is not None else 1e-4
    print(f"{case.name}/log_psi_batched: max={stats['max']:.3e} mean={stats['mean']:.3e} "
          f"p99={stats['p99']:.3e} (tol {tol:.1e})")
    assert (np.asarray(sign) == case.data["sign"]).all()
    assert stats["max"] <= tol
