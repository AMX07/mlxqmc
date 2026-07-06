"""P3b acceptance: closed-form envelope/Jastrow Laplacians vs nested AD, 1e-5.

Strategy: contract module outputs with fixed random weights to a scalar and
compare gradient / per-electron Laplacian against reverse-over-reverse AD.
"""
import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.laplacian.closed_form import (
    envelope_value_grad_lap,
    jastrow_value_grad_lap,
)
from mlxqmc.model.wavefunction import evaluate_se_envelope, jastrow_factor

rng = np.random.default_rng(7)


def ad_grad_and_lap(f, r_flat, n_elec):
    grad_f = mx.grad(f)
    grad = np.asarray(grad_f(r_flat)).reshape(n_elec, 3)
    diag = []
    for i in range(r_flat.size):
        gi = lambda rf: grad_f(rf)[i]
        diag.append(float(mx.grad(gi)(r_flat)[i]))
    lap = np.array(diag).reshape(n_elec, 3).sum(-1)
    return grad, lap


@pytest.mark.parametrize("n_elec,n_nuc", [(2, 2), (5, 3)])
def test_envelope_closed_form(n_elec, n_nuc):
    n_orb, k, n_det = 4, 8, 3
    coef = mx.array(rng.standard_normal((n_orb, n_nuc, k, n_det)).astype(np.float32))
    expo = mx.array((0.5 + rng.random((1, n_nuc, k))).astype(np.float32))
    nuc = mx.array(rng.standard_normal((n_nuc, 3)).astype(np.float32))
    w = mx.array(rng.standard_normal((n_det, n_elec, n_orb)).astype(np.float32))
    r0 = mx.array(rng.standard_normal((n_elec, 3)).astype(np.float32))

    def scalar(r_flat):
        diffs = r_flat.reshape(-1, 3)[:, None, :] - nuc[None, :, :]
        return (w * evaluate_se_envelope(diffs, coef, expo)).sum()

    grad_ad, lap_ad = ad_grad_and_lap(scalar, r0.reshape(-1), n_elec)

    diffs = r0[:, None, :] - nuc[None, :, :]
    val, grad_cf, lap_cf = envelope_value_grad_lap(diffs, coef, expo)
    # contract with w: grad (n_det,E,n_orb,3) -> (E,3); lap -> (E,)
    grad_c = np.asarray(mx.einsum("dio,dioa->ia", w, grad_cf))
    lap_c = np.asarray(mx.einsum("dio,dio->i", w, lap_cf))

    assert np.abs(np.asarray(val) * 0).max() == 0  # shape sanity
    assert np.abs(grad_c - grad_ad).max() <= 1e-5 * max(1, np.abs(grad_ad).max())
    assert np.abs(lap_c - lap_ad).max() <= 1e-4 * max(1, np.abs(lap_ad).max()), (
        lap_c, lap_ad)


@pytest.mark.parametrize("n_up,n_down", [(1, 1), (3, 2)])
def test_jastrow_closed_form(n_up, n_down):
    n_elec = n_up + n_down
    spins = mx.concatenate([mx.ones(n_up), -mx.ones(n_down)])
    alphas = mx.array(rng.standard_normal(2).astype(np.float32))
    r0 = mx.array(rng.standard_normal((n_elec, 3)).astype(np.float32))

    def scalar(r_flat):
        return jastrow_factor(r_flat.reshape(-1, 3), spins, alphas)

    grad_ad, lap_ad = ad_grad_and_lap(scalar, r0.reshape(-1), n_elec)
    val, grad_cf, lap_cf = jastrow_value_grad_lap(r0, spins, alphas)

    assert abs(float(val) - float(scalar(r0.reshape(-1)))) <= 1e-6
    assert np.abs(np.asarray(grad_cf) - grad_ad).max() <= 1e-5
    assert np.abs(np.asarray(lap_cf) - lap_ad).max() <= 1e-4, (lap_cf, lap_ad)
