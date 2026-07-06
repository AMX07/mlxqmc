"""Slow-path derivative oracle (Phase 3a).

Correct but slow: used as the test oracle and for small-system work, not the
production Laplacian path. Gradient via mx.grad; per-electron Laplacian via
forward-over-reverse (jvp of grad), one jvp per coordinate.
"""
import mlx.core as mx

from ..model.wavefunction import log_psi


def _log_psi_flat(params, mol, mol_params, r_flat):
    _, log = log_psi(params, mol, mol_params, r_flat.reshape(-1, 3))
    return log


def grad_log_psi(params, mol, mol_params, r):
    """d log|psi| / dr, shape (E, 3)."""
    f = lambda rf: _log_psi_flat(params, mol, mol_params, rf)
    g = mx.grad(f)(r.reshape(-1))
    return g.reshape(-1, 3)


def per_electron_laplacian_oracle(params, mol, mol_params, r):
    """(lap, grad): per-electron Laplacian (E,) and gradient (E, 3).

    Reverse-over-reverse: H_ii = d/dx_i [grad f]_i. Forward-over-reverse
    (jvp of grad) would be cheaper but MLX 0.31.2 does not apply
    custom_function .jvp rules (see PORTING_NOTES.md), and log|psi| contains
    custom slogdet/inv nodes; vjp-of-vjp composes correctly.
    """
    n = r.size
    f = lambda rf: _log_psi_flat(params, mol, mol_params, rf)
    grad_f = mx.grad(f)
    r_flat = r.reshape(-1)
    grad = grad_f(r_flat)
    diag = []
    for i in range(n):
        gi = lambda rf: grad_f(rf)[i]
        diag.append(mx.grad(gi)(r_flat)[i])
    lap = mx.stack(diag).reshape(-1, 3).sum(-1)
    return lap, grad.reshape(-1, 3)
