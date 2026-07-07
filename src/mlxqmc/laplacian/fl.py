"""Phase 3c: forward-Laplacian mini-library.

Each value in the computation carries a triple

    FL(x, j, l):  x value, shape S
                  j jacobian d x / d r_k, shape (n, *S), n = 3*n_elec
                  l laplacian sum_k d^2 x / d r_k^2, shape S

propagated with the LapNet/folx rules (arXiv:2307.08214):

    elementwise phi:  j' = phi'(x) j ;  l' = phi''(x) sum_k j_k^2 + phi'(x) l
    bilinear b(a,b):  j' = b(j_a, b) + b(a, j_b)
                      l' = b(l_a, b) + b(a, l_b) + 2 sum_k b(j_ak, j_bk)
    linear maps pass through j and l unchanged.

Constants are plain mx.arrays; FL nodes are only created for x-dependent
values. Rules are written for a single configuration (no batch dim); batch
by looping or vmap at the driver level.
"""
from typing import NamedTuple, Union

import mlx.core as mx

from ..model.slogdet import inv, slogdet as slogdet_cf


class FL(NamedTuple):
    x: mx.array
    j: mx.array
    l: mx.array


Arg = Union[FL, mx.array, float, int]


def fl_input(r_flat: mx.array) -> FL:
    n = r_flat.size
    return FL(r_flat, mx.eye(n), mx.zeros((n,)))


def fl_input_batched(r: mx.array) -> FL:
    """Batched input (B, n): jacobian axis 0 is the config's own n coords;
    batch elements are independent (block-diagonal jacobian, stored dense
    per config as (n, B, n))."""
    b, n = r.shape
    j = mx.broadcast_to(mx.eye(n)[:, None, :], (n, b, n))
    return FL(r, j, mx.zeros((b, n)))


def is_fl(a: Arg) -> bool:
    return isinstance(a, FL)


# --------------------------------------------------------------------------
# elementwise
# --------------------------------------------------------------------------
def _elementwise(a: FL, fx, d1, d2) -> FL:
    """fx = phi(a.x); d1 = phi'(a.x); d2 = phi''(a.x)."""
    jsq = (a.j * a.j).sum(axis=0)
    return FL(fx, d1[None] * a.j, d2 * jsq + d1 * a.l)


def tanh(a: FL) -> FL:
    t = mx.tanh(a.x)
    d1 = 1 - t * t
    return _elementwise(a, t, d1, -2 * t * d1)


def sigmoid(a: FL) -> FL:
    s = mx.sigmoid(a.x)
    d1 = s * (1 - s)
    return _elementwise(a, s, d1, d1 * (1 - 2 * s))


def exp(a: FL) -> FL:
    e = mx.exp(a.x)
    return _elementwise(a, e, e, e)


def log_sigmoid(a: FL) -> FL:
    s = mx.sigmoid(a.x)
    # log sigmoid' = 1 - s ; '' = -s(1-s)
    return _elementwise(a, -mx.logaddexp(-a.x, 0.0), 1 - s, -s * (1 - s))


def sqrt_shifted(a: FL, eps: float) -> FL:
    """sqrt(a + eps) elementwise (the oneqmc norm convention)."""
    v = mx.sqrt(a.x + eps)
    d1 = 0.5 / v
    d2 = -0.25 / (v * (a.x + eps))
    return _elementwise(a, v, d1, d2)


def reciprocal(a: FL) -> FL:
    v = 1.0 / a.x
    return _elementwise(a, v, -v * v, 2 * v * v * v)


def log_abs(a: FL) -> FL:
    v = mx.log(mx.abs(a.x))
    d1 = 1.0 / a.x
    return _elementwise(a, v, d1, -d1 * d1)


# --------------------------------------------------------------------------
# arithmetic
# --------------------------------------------------------------------------
def add(a: Arg, b: Arg) -> FL:
    if is_fl(a) and is_fl(b):
        return FL(a.x + b.x, a.j + b.j, a.l + b.l)
    if is_fl(a):
        x = a.x + b
        return FL(x, mx.broadcast_to(a.j, (a.j.shape[0], *x.shape)), a.l + mx.zeros_like(x))
    return add(b, a)


def sub(a: Arg, b: Arg) -> FL:
    return add(a, neg(b) if is_fl(b) else -b)


def neg(a: FL) -> FL:
    return FL(-a.x, -a.j, -a.l)


def mul(a: Arg, b: Arg) -> FL:
    if is_fl(a) and is_fl(b):
        x = a.x * b.x
        j = a.j * b.x[None] + a.x[None] * b.j
        l = a.l * b.x + a.x * b.l + 2 * (a.j * b.j).sum(axis=0)
        return FL(x, j, l)
    if is_fl(a):  # b constant
        x = a.x * b
        bb = b[None] if isinstance(b, mx.array) else b
        return FL(x, a.j * bb, a.l * b)
    return mul(b, a)


def div(a: Arg, b: Arg) -> FL:
    if is_fl(b):
        return mul(a, reciprocal(b))
    return mul(a, 1.0 / b)


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def reshape(a: FL, *shape) -> FL:
    n = a.j.shape[0]
    return FL(a.x.reshape(*shape), a.j.reshape(n, *a.x.reshape(*shape).shape),
              a.l.reshape(*shape))


def transpose(a: FL, axes) -> FL:
    jaxes = (0, *[ax + 1 for ax in axes])
    return FL(a.x.transpose(*axes), a.j.transpose(*jaxes), a.l.transpose(*axes))


def getitem(a: FL, idx) -> FL:
    """Static slicing/indexing on the value axes."""
    jidx = (slice(None), *(idx if isinstance(idx, tuple) else (idx,)))
    return FL(a.x[idx], a.j[jidx], a.l[idx])


def concat(parts, axis: int) -> FL:
    axis = axis if axis >= 0 else parts[0].x.ndim + axis
    return FL(
        mx.concatenate([p.x for p in parts], axis=axis),
        mx.concatenate([p.j for p in parts], axis=axis + 1),
        mx.concatenate([p.l for p in parts], axis=axis),
    )


def fsum(a: FL, axis=None, keepdims: bool = False) -> FL:
    if axis is None:
        return FL(a.x.sum(), a.j.sum(axis=tuple(range(1, a.j.ndim))), a.l.sum())
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(ax if ax >= 0 else a.x.ndim + ax for ax in axes)
    jaxes = tuple(ax + 1 for ax in axes)
    return FL(a.x.sum(axis=axes, keepdims=keepdims),
              a.j.sum(axis=jaxes, keepdims=keepdims),
              a.l.sum(axis=axes, keepdims=keepdims))


def fmax(a: FL, axis: int = -1, keepdims: bool = False) -> FL:
    """max along an axis, treated as locally constant selection (piecewise)."""
    x = a.x.max(axis=axis, keepdims=True)
    sel = mx.stop_gradient((a.x == x).astype(a.x.dtype))
    # in case of ties pick proportional weights (measure-zero event)
    sel = sel / sel.sum(axis=axis, keepdims=True)
    j = (a.j * sel[None]).sum(axis=axis + 1 if axis >= 0 else axis, keepdims=keepdims)
    l = (a.l * sel).sum(axis=axis, keepdims=keepdims)
    xo = x if keepdims else x.squeeze(axis)
    return FL(xo, j, l)


# --------------------------------------------------------------------------
# linear & bilinear
# --------------------------------------------------------------------------
def linear_const(a: FL, w: mx.array, b: mx.array | None = None) -> FL:
    """a @ w (+ b) with constant w, b."""
    x = a.x @ w
    if b is not None:
        x = x + b
    return FL(x, a.j @ w, a.l @ w)


def einsum_const(pattern: str, const: mx.array, a: FL) -> FL:
    """einsum(pattern, const, a.*) — linear in a."""
    in1, rest = pattern.split(",")
    in2, out = rest.split("->")
    jpattern = f"{in1},z{in2}->z{out}"
    return FL(
        mx.einsum(pattern, const, a.x),
        mx.einsum(jpattern, const, a.j),
        mx.einsum(pattern, const, a.l),
    )


def bilinear(pattern: str, a: FL, b: FL) -> FL:
    """einsum(pattern, a, b) with both arguments x-dependent."""
    in1, rest = pattern.split(",")
    in2, out = rest.split("->")
    p_ja = f"z{in1},{in2}->z{out}"
    p_jb = f"{in1},z{in2}->z{out}"
    p_jj = f"z{in1},z{in2}->{out}"
    x = mx.einsum(pattern, a.x, b.x)
    j = mx.einsum(p_ja, a.j, b.x) + mx.einsum(p_jb, a.x, b.j)
    l = (mx.einsum(pattern, a.l, b.x) + mx.einsum(pattern, a.x, b.l)
         + 2 * mx.einsum(p_jj, a.j, b.j))
    return FL(x, j, l)


# --------------------------------------------------------------------------
# composites
# --------------------------------------------------------------------------
def layer_norm(a: FL, eps: float) -> FL:
    d = a.x.shape[-1]
    mean = fsum(a, axis=-1, keepdims=True)
    mean = FL(mean.x / d, mean.j / d, mean.l / d)
    centered = sub(a, mean)
    var = fsum(mul(centered, centered), axis=-1, keepdims=True)
    var = FL(var.x / d, var.j / d, var.l / d)
    rstd = reciprocal(sqrt_shifted(var, eps))
    return mul(centered, rstd)


def softmax(a: FL, axis: int) -> FL:
    m = fmax(a, axis=axis, keepdims=True)
    e = exp(sub(a, m))
    return div(e, fsum(e, axis=axis, keepdims=True))


def slogdet(a: FL) -> tuple[mx.array, FL]:
    """slogdet over the last two axes; any leading dims (batch, dets).

    Returns (sign, FL(logabsdet)). Rules:
        J_logdet[k] = tr(A^-1 J_k)
        L_logdet    = tr(A^-1 L) - sum_k tr(A^-1 J_k A^-1 J_k)
    """
    sign, logdet = slogdet_cf(a.x)
    a_inv = inv(a.x)  # (..., E, E)
    b = a_inv[None] @ a.j  # (n, ..., E, E)
    j = mx.diagonal(b, axis1=-2, axis2=-1).sum(-1)  # tr per (k, ...)
    l1 = (a_inv * mx.swapaxes(a.l, -1, -2)).sum(axis=(-1, -2))  # tr(A^-1 L)
    l2 = (b * mx.swapaxes(b, -1, -2)).sum(axis=(-1, -2)).sum(axis=0)
    return mx.stop_gradient(sign), FL(logdet, j, l1 - l2)


def signed_logsumexp(logs: FL, signs: mx.array, mask_width: float = 15.0):
    """log|sum_i s_i e^{l_i}| over the last axis, with oneqmc's stabilization:
    determinants more than `mask_width` below the max are dropped from the
    jacobian/laplacian (their fp32 derivatives are garbage and their weight
    is < 3e-7)."""
    keep = mx.stop_gradient(
        (logs.x > logs.x.max(axis=-1, keepdims=True) - mask_width).astype(logs.x.dtype)
    )
    logs = FL(logs.x, logs.j * keep[None], logs.l * keep)
    m = fmax(logs, axis=-1, keepdims=True)
    e = exp(sub(logs, m))  # masked-out dets: value exp(l - m) <= e^-15, keep
    s = fsum(mul(e, signs), axis=-1)
    out_sign = mx.stop_gradient(mx.sign(s.x))
    return add(log_abs(s), FL(m.x.squeeze(-1), m.j.squeeze(-1), m.l.squeeze(-1))), out_sign
