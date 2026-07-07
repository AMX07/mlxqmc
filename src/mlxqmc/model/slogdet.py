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
    """Matrix inverse with one Newton refinement step: X <- X(2I - AX).

    Orbformer determinant matrices can be near-singular (cond ~1e6 on some
    configurations); plain fp32 LAPACK inv leaves ||AX - I|| ~ 1e-2 there,
    which the slogdet jacobian amplifies. One refinement step squares the
    residual for the cost of two small matmuls.
    """
    with mx.stream(mx.cpu):
        x = mx.linalg.inv(a)
        if a.dtype == mx.float64:  # fp64 needs no refinement
            return x
        eye = mx.eye(a.shape[-1], dtype=a.dtype)
        return x @ (2.0 * eye - a @ x)


def _first(x):
    # MLX passes a bare array (not a tuple) for single-argument functions.
    return x if isinstance(x, mx.array) else x[0]


@mx.custom_function
def to_f64(a: mx.array) -> mx.array:
    """fp32 -> fp64 cast whose backward is pinned to the CPU stream.

    A plain .astype inside a cpu-stream block gets its vjp placed on the
    caller's default (GPU) stream, where fp64 raises. Custom vjps keep the
    whole fp64 det block CPU-resident under reverse-mode AD.
    """
    return a.astype(mx.float64, stream=mx.cpu)


@to_f64.vjp
def to_f64_vjp(primals, cotangents, output):
    return _first(cotangents).astype(mx.float32, stream=mx.cpu)


@to_f64.vmap
def to_f64_vmap(inputs, axes):
    a = _first(inputs)
    return a.astype(mx.float64, stream=mx.cpu), axes if isinstance(axes, int) else axes[0]


@mx.custom_function
def to_f32(a: mx.array) -> mx.array:
    return a.astype(mx.float32, stream=mx.cpu)


@to_f32.vjp
def to_f32_vjp(primals, cotangents, output):
    return _first(cotangents).astype(mx.float64, stream=mx.cpu)


@to_f32.vmap
def to_f32_vmap(inputs, axes):
    a = _first(inputs)
    return a.astype(mx.float32, stream=mx.cpu), axes if isinstance(axes, int) else axes[0]


@inv.jvp
def inv_jvp(primals, tangents, output):
    da = _first(tangents)
    with mx.stream(mx.cpu):
        return -output @ da @ output


@inv.vjp
def inv_vjp(primals, cotangents, output):
    ct = _first(cotangents)
    with mx.stream(mx.cpu):
        it = mx.swapaxes(output, -1, -2)
        return -(it @ ct @ it)


@mx.custom_function
def slogdet(a: mx.array):
    """(sign, logabsdet) over the last two axes. Batched. CPU-stream LU.

    Permutation parity: each LAPACK pivot entry with pivots[i] != i is one
    row transposition, so parity = (-1)^#{i: pivots[i] != i}. Pure MLX ops
    (no host round-trip) so the primal works under tracing.
    """
    with mx.stream(mx.cpu):
        lu, pivots = mx.linalg.lu_factor(a)
        diag = mx.diagonal(lu, axis1=-2, axis2=-1)
        logabsdet = mx.log(mx.abs(diag)).sum(-1)
        sign = mx.prod(mx.sign(diag), axis=-1)
        idx = mx.arange(pivots.shape[-1])
        parity = mx.prod(mx.where(pivots != idx, -1.0, 1.0), axis=-1)
        return sign * parity.astype(a.dtype), logabsdet


@slogdet.jvp
def slogdet_jvp(primals, tangents, output):
    a = _first(primals)
    da = _first(tangents)
    sign, _ = output
    with mx.stream(mx.cpu):
        a_inv = inv(a)
        dlogdet = mx.einsum("...ij,...ji->...", a_inv, da)
        return mx.zeros_like(sign), dlogdet


@slogdet.vjp
def slogdet_vjp(primals, cotangents, output):
    a = _first(primals)
    _, ct_logdet = cotangents
    with mx.stream(mx.cpu):
        a_inv_t = mx.swapaxes(inv(a), -1, -2)
        return ct_logdet[..., None, None] * a_inv_t


@slogdet.vmap
def slogdet_vmap(inputs, axes):
    # lu_factor is natively batched; inline the primal (calling the custom
    # function from inside its own vmap rule re-enters vmap tracing and
    # fails on the raw LUF primitive).
    a = _first(inputs)
    ax = axes if isinstance(axes, int) else axes[0]
    a = mx.moveaxis(a, ax, 0)
    with mx.stream(mx.cpu):
        lu, pivots = mx.linalg.lu_factor(a)
        diag = mx.diagonal(lu, axis1=-2, axis2=-1)
        logabsdet = mx.log(mx.abs(diag)).sum(-1)
        sign = mx.prod(mx.sign(diag), axis=-1)
        idx = mx.arange(pivots.shape[-1])
        parity = mx.prod(mx.where(pivots != idx, -1.0, 1.0), axis=-1)
        return (sign * parity.astype(a.dtype), logabsdet), (0, 0)
