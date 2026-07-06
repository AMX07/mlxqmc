"""P3a acceptance: nested-AD oracle vs fp64 JAX fixtures.

Gradient rel err <= 1e-3; per-electron Laplacian rel err <= 1e-2
(distributions reported; Laplacians amplify fp32 noise).
"""
import mlx.core as mx
import numpy as np

from mlxqmc.laplacian import grad_log_psi, per_electron_laplacian_oracle

N_CHECK = 16  # oracle is slow; check a subset of configs


def rel_err(got, want, floor=1e-3):
    got = np.asarray(got, dtype=np.float64)
    return np.abs(got - want) / np.maximum(np.abs(want), floor)


def summarize(name, errs, tol):
    errs = np.concatenate([e.ravel() for e in errs])
    stats = (errs.max(), errs.mean(), np.percentile(errs, 99))
    print(f"{name}: max={stats[0]:.3e} mean={stats[1]:.3e} p99={stats[2]:.3e} (tol {tol:.0e})")
    return stats


def test_gradient(case, params):
    errs = []
    for i in range(min(N_CHECK, len(case.electrons))):
        g = grad_log_psi(params, case.mol, case.mol_params, mx.array(case.electrons[i]))
        want = case.data["grad_log_psi"][i].reshape(-1, 3)
        errs.append(rel_err(np.asarray(g), want, floor=np.abs(want).max() * 1e-2))
    stats = summarize(f"{case.name}/grad_log_psi rel", errs, 1e-3)
    assert stats[0] <= 1e-3


def test_per_electron_laplacian(case, params):
    errs = []
    for i in range(min(N_CHECK, len(case.electrons))):
        lap, _ = per_electron_laplacian_oracle(
            params, case.mol, case.mol_params, mx.array(case.electrons[i]))
        want = case.data["per_elec_lap"][i]
        errs.append(rel_err(np.asarray(lap), want, floor=np.abs(want).max() * 1e-2))
    stats = summarize(f"{case.name}/per_elec_lap rel", errs, 1e-2)
    assert stats[0] <= 1e-2
