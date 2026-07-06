"""Phase 3b: hand-derived per-electron Laplacians for envelopes and Jastrow.

Both modules are sums of radial functions g(r) with r = sqrt(|d|^2 + eps),
d = x_i - c. For such terms, w.r.t. the 3 coordinates of one electron:

    grad g(r)  = g'(r) * d / r
    lap  g(r)  = g''(r) * |d|^2 / r^2 + g'(r) * (3*r^2 - |d|^2) / r^3

(with |d|^2 = r^2 - eps kept explicit so the eps convention stays exact).

For g(r) = exp(-z r):  g' = -z g,  g'' = z^2 g.
"""
import mlx.core as mx

from ..model.layers import softplus


def _radial_parts(diffs_xyz, eps=1e-26):
    """r, |d|^2 for diffs (..., 3)."""
    d2 = (diffs_xyz * diffs_xyz).sum(-1)
    r = mx.sqrt(d2 + eps)
    return r, d2


def envelope_value_grad_lap(diffs_xyz, coef, exponents):
    """Value/gradient/per-electron-Laplacian of the SE envelope.

    diffs_xyz: (E_s, N, 3); coef: (n_orb, N, K, n_det); exponents: (1, N, K)
    Returns:
      value (n_det, E_s, n_orb)
      grad  (E_s, 3, n_det, E_s?, n_orb) collapsed: d value[d,i,o] / d x_{i,a}
            -> (n_det, E_s, n_orb, 3)   (only electron i moves row i)
      lap   (n_det, E_s, n_orb)         (sum over the 3 coords of electron i)
    """
    zeta = exponents[0]  # (N, K)
    r, d2 = _radial_parts(diffs_xyz)  # (E_s, N)
    g = mx.exp(-zeta[None] * r[..., None])  # (E_s, N, K)
    # dg/dr = -zeta g ; d2g/dr2 = zeta^2 g
    dr_dx = diffs_xyz[..., None, :] / r[..., None, None]  # (E_s, N, 1, 3) unit-ish vector
    dg = (-zeta[None] * g)[..., None] * dr_dx  # (E_s, N, K, 3)
    lap_r = (3.0 * r * r - d2) / (r * r * r)  # (E_s, N)
    lap_g = (zeta[None] ** 2) * g * (d2 / (r * r))[..., None] \
        + (-zeta[None] * g) * lap_r[..., None]  # (E_s, N, K)
    value = mx.einsum("ojkd,ijk->dio", coef, g)
    grad = mx.einsum("ojkd,ijka->dioa", coef, dg)
    lap = mx.einsum("ojkd,ijk->dio", coef, lap_g)
    return value, grad, lap


def jastrow_value_grad_lap(r_elec, spins, alphas):
    """Value, gradient (E, 3) and per-electron Laplacian (E,) of the Jastrow.

    J = sum_{i<j} c_ij * alpha_ij * exp(-r_ij / alpha_ij), with
    c_ij = -1/4 (same spin) or -1/2 (opposite spin). Per-electron terms sum
    over the pair partner; each pair contributes to both electrons.
    """
    e = r_elec.shape[0]
    alpha_par = softplus(alphas[0])
    alpha_anti = softplus(alphas[1])
    diffs = r_elec[:, None, :] - r_elec[None, :, :]
    r, d2 = _radial_parts(diffs)  # (E, E); diagonal r = sqrt(eps)
    anti = (spins[:, None] != spins[None, :]).astype(r.dtype)
    off_diag = 1.0 - mx.eye(e)
    c = (-0.25 * (1 - anti) - 0.5 * anti) * off_diag  # (E, E)
    alpha = alpha_par * (1 - anti) + alpha_anti * anti

    g = alpha * mx.exp(-r / alpha)  # (E, E)
    value = 0.5 * (c * g).sum()  # each unordered pair counted once

    dg_dr = -mx.exp(-r / alpha)  # d/dr [alpha e^{-r/alpha}]
    d2g_dr2 = mx.exp(-r / alpha) / alpha
    # Diagonal-safe denominators: r_ii = sqrt(eps) ~ 1e-13, and r^3 ~ 1e-39
    # is subnormal — Metal flushes it to zero, so c_ii=0 times inf gives NaN.
    # c is zero on the diagonal, so any finite denominator is exact.
    r_safe = r + mx.eye(e)
    # For electron i: sum over partners j of c_ij * g'(r_ij) * (x_i - x_j)/r_ij
    grad = ((c * dg_dr / r_safe)[..., None] * diffs).sum(axis=1)  # (E, 3)
    lap_r = (3.0 * r * r - d2) / (r_safe * r_safe * r_safe)
    lap = (c * (d2g_dr2 * d2 / (r_safe * r_safe) + dg_dr * lap_r)).sum(axis=1)  # (E,)
    return value, grad, lap
