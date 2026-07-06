"""slogdet for MLX with full first- and second-order AD support.

MLX has no det/slogdet, and all linalg decompositions are CPU-stream-only
(see capability_report.md). We build slogdet from lu_factor on the CPU
stream, with pivot-permutation parity for the sign, and register custom
derivatives:

    d logabsdet = tr(A^-1 dA)          (jvp)
    dL/dA       = ct_logdet * A^-T     (vjp)

The sign output is piecewise constant, so its derivative is zero. inv() is
itself wrapped as a custom function (d(A^-1) = -A^-1 dA A^-1) so that
nested AD (the Phase 3a Laplacian oracle) works through slogdet.
"""
import mlx.core as mx


@mx.custom_function
def inv(a: mx.array) -> mx.array:
    return mx.linalg.inv(a, stream=mx.cpu)


def _first(x):
    # MLX passes a bare array (not a tuple) for single-argument functions.
    return x if isinstance(x, mx.array) else x[0]


@inv.jvp
def inv_jvp(primals, tangents, output):
    da = _first(tangents)
    return -output @ da @ output


@inv.vjp
def inv_vjp(primals, cotangents, output):
    ct = _first(cotangents)
    it = mx.swapaxes(output, -1, -2)
    return -(it @ ct @ it)


@mx.custom_function
def slogdet(a: mx.array):
    """(sign, logabsdet) over the last two axes. Batched. CPU-stream LU.

    Permutation parity: each LAPACK pivot entry with pivots[i] != i is one
    row transposition, so parity = (-1)^#{i: pivots[i] != i}. Pure MLX ops
    (no host round-trip) so the primal works under tracing.
    """
    lu, pivots = mx.linalg.lu_factor(a, stream=mx.cpu)
    diag = mx.diagonal(lu, axis1=-2, axis2=-1)
    logabsdet = mx.log(mx.abs(diag)).sum(-1)
    sign = mx.prod(mx.sign(diag), axis=-1)
    idx = mx.arange(pivots.shape[-1])
    parity = mx.prod(mx.where(pivots != idx, -1.0, 1.0), axis=-1)
    return sign * parity, logabsdet


@slogdet.jvp
def slogdet_jvp(primals, tangents, output):
    a = _first(primals)
    da = _first(tangents)
    sign, _ = output
    a_inv = inv(a)
    dlogdet = mx.einsum("...ij,...ji->...", a_inv, da)
    return mx.zeros_like(sign), dlogdet


@slogdet.vjp
def slogdet_vjp(primals, cotangents, output):
    a = _first(primals)
    _, ct_logdet = cotangents
    a_inv_t = mx.swapaxes(inv(a), -1, -2)
    return ct_logdet[..., None, None] * a_inv_t


@slogdet.vmap
def slogdet_vmap(inputs, axes):
    a = _first(inputs)
    ax = axes if isinstance(axes, int) else axes[0]
    a = mx.moveaxis(a, ax, 0)
    return slogdet(a), (0, 0)
