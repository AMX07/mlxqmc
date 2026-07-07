"""P3c property tests: each forward-Laplacian rule vs nested-AD on random
tensors.

Scheme: feed the rule an FL input built from g(r) = (A r)^2 + B r (nonzero
jacobian AND laplacian), contract the rule output with random weights to a
scalar, and compare value/grad/laplacian against reverse-over-reverse mx AD
of the plain-mx composite.
"""
import functools

import mlx.core as mx
import numpy as np
import pytest

import mlxqmc.laplacian.fl as fl

rng = np.random.default_rng(3)
N = 5  # input dim


def make_input(shape):
    """FL input g(r) = (Ar)^2 + Br at random r, plus the plain-mx map."""
    size = int(np.prod(shape))
    A = mx.array(rng.standard_normal((N, size)).astype(np.float32) * 0.5)
    B = mx.array(rng.standard_normal((N, size)).astype(np.float32) * 0.5)
    r = mx.array(rng.standard_normal(N).astype(np.float32))

    def g(rv):
        u = rv @ A
        return (u * u + rv @ B).reshape(shape)

    u = r @ A
    x = (u * u + r @ B).reshape(shape)
    j = (2 * u[None] * A + B).T.reshape(N, *shape)  # d x_s / d r_k
    j = mx.moveaxis((2 * u[None, :] * A + B), 0, 0).reshape(N, *shape)
    l = (2 * (A * A).sum(0)).reshape(shape)
    return fl.FL(x, j, l), g, r


def check(fl_out, mx_fn, g, r, tol_v=2e-5, tol_j=2e-4, tol_l=2e-3):
    """Compare FL triple of scalar-contracted output vs nested AD."""
    w = mx.array(rng.standard_normal(fl_out.x.shape).astype(np.float32))

    def scalar(rv):
        return (w * mx_fn(g(rv))).sum()

    val = float((w * fl_out.x).sum())
    jac = np.asarray((w[None] * fl_out.j).sum(axis=tuple(range(1, fl_out.j.ndim))))
    lap = float((w * fl_out.l).sum())

    ref_v = float(scalar(r))
    grad_f = mx.grad(scalar)
    ref_j = np.asarray(grad_f(r))
    diag = []
    for i in range(N):
        gi = lambda rv: grad_f(rv)[i]
        diag.append(float(mx.grad(gi)(r)[i]))
    ref_l = float(np.sum(diag))

    scale_v = max(1.0, abs(ref_v))
    scale_j = max(1.0, np.abs(ref_j).max())
    scale_l = max(1.0, abs(ref_l))
    assert abs(val - ref_v) <= tol_v * scale_v, (val, ref_v)
    assert np.abs(jac - ref_j).max() <= tol_j * scale_j, (jac, ref_j)
    assert abs(lap - ref_l) <= tol_l * scale_l, (lap, ref_l)


ELEMENTWISE = {
    "tanh": (fl.tanh, mx.tanh),
    "sigmoid": (fl.sigmoid, mx.sigmoid),
    "exp": (lambda a: fl.exp(fl.mul(a, 0.3)), lambda x: mx.exp(0.3 * x)),
    "log_sigmoid": (fl.log_sigmoid, lambda x: -mx.logaddexp(-x, 0.0)),
    "sqrt_shifted": (lambda a: fl.sqrt_shifted(fl.mul(a, a), 0.1),
                     lambda x: mx.sqrt(x * x + 0.1)),
    "reciprocal": (lambda a: fl.reciprocal(fl.add(fl.mul(a, a), 1.0)),
                   lambda x: 1.0 / (x * x + 1.0)),
    "log_abs": (lambda a: fl.log_abs(fl.add(fl.mul(a, a), 1.0)),
                lambda x: mx.log(mx.abs(x * x + 1.0))),
    "abs_via_mul": (lambda a: fl.mul(a, 2.0), lambda x: 2.0 * x),
}


@pytest.mark.parametrize("name", sorted(ELEMENTWISE))
def test_elementwise(name):
    f_fl, f_mx = ELEMENTWISE[name]
    a, g, r = make_input((3, 4))
    check(f_fl(a), f_mx, g, r)


def test_add_mul_fl_fl():
    a, ga, r = make_input((3, 4))
    # second FL input derived from the same r through the rule graph
    b = fl.tanh(a)
    check(fl.add(a, b), lambda x: x + mx.tanh(x), ga, r)
    check(fl.mul(a, b), lambda x: x * mx.tanh(x), ga, r)
    check(fl.div(b, fl.add(fl.mul(a, a), 1.0)),
          lambda x: mx.tanh(x) / (x * x + 1.0), ga, r)


def test_broadcast_mul():
    a, g, r = make_input((3, 4))
    row = fl.fsum(a, axis=0, keepdims=True)  # (1, 4)
    check(fl.mul(a, row), lambda x: x * x.sum(axis=0, keepdims=True), g, r)


def test_structure_ops():
    a, g, r = make_input((3, 4))
    check(fl.reshape(a, 12), lambda x: x.reshape(12), g, r)
    check(fl.transpose(a, (1, 0)), lambda x: x.transpose(1, 0), g, r)
    check(fl.getitem(a, (slice(1, 3), slice(0, 2))), lambda x: x[1:3, 0:2], g, r)
    check(fl.fsum(a, axis=-1), lambda x: x.sum(-1), g, r)
    check(fl.fsum(a), lambda x: x.sum(), g, r)
    check(fl.concat([a, fl.tanh(a)], axis=1),
          lambda x: mx.concatenate([x, mx.tanh(x)], axis=1), g, r)


def test_linear_and_einsum_const():
    a, g, r = make_input((3, 4))
    w = mx.array(rng.standard_normal((4, 6)).astype(np.float32))
    b = mx.array(rng.standard_normal(6).astype(np.float32))
    check(fl.linear_const(a, w, b), lambda x: x @ w + b, g, r)
    c = mx.array(rng.standard_normal((5, 3)).astype(np.float32))
    check(fl.einsum_const("qi,ij->qj", c, a), lambda x: mx.einsum("qi,ij->qj", c, x), g, r)


def test_bilinear():
    a, g, r = make_input((3, 4))
    b = fl.tanh(a)
    check(fl.bilinear("ik,jk->ij", a, b),
          lambda x: mx.einsum("ik,jk->ij", x, mx.tanh(x)), g, r)
    # the attention patterns, driven off a single input r so both operands
    # share the same jacobian/laplacian source (as they do in the real model,
    # where queries/keys/values all derive from the same electron features)
    q, gq, rq = make_input((3, 2, 4))  # (Q=3, H=2, C=4)
    k = fl.tanh(q)  # (K=3, H=2, C=4), same leading dim as q (Q==K here)
    check(fl.bilinear("qhc,khc->qkh", q, k),
          lambda x: mx.einsum("qhc,khc->qkh", x, mx.tanh(x)), gq, rq)
    attn = fl.softmax(fl.bilinear("qhc,khc->qkh", q, k), axis=-2)  # (Q,K,H)
    values = fl.tanh(k)  # (K,H,C) reuse as (K,H,F): tanh(tanh(q))
    check(fl.bilinear("qkh,khf->qhf", attn, values),
          lambda x: mx.einsum(
              "qkh,khf->qhf",
              mx.softmax(mx.einsum("qhc,khc->qkh", x, mx.tanh(x)), axis=-2),
              mx.tanh(mx.tanh(x))),
          gq, rq)


def test_layer_norm_and_softmax():
    a, g, r = make_input((3, 8))

    def ln_mx(x, eps):
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) * mx.rsqrt(v + eps)

    check(fl.layer_norm(a, 1e-2), functools.partial(ln_mx, eps=1e-2), g, r)
    check(fl.layer_norm(a, 1.0), functools.partial(ln_mx, eps=1.0), g, r)
    check(fl.softmax(a, axis=-1), lambda x: mx.softmax(x, axis=-1), g, r)
    check(fl.softmax(a, axis=-2), lambda x: mx.softmax(x, axis=-2), g, r)


def test_slogdet_rule():
    a, g, r = make_input((2, 3, 3))
    eye = mx.eye(3) * 4.0

    def make_mat_mx(x):
        return x + eye[None]

    m = fl.add(a, eye[None])
    sign, ld = fl.slogdet(m)

    def scalar(rv):
        _, ref = mx.linalg.lu_factor(make_mat_mx(g(rv)), stream=mx.cpu)
        raise RuntimeError  # not used; slogdet oracle below

    # oracle via custom slogdet (has vjp) on plain values
    from mlxqmc.model.slogdet import slogdet as slogdet_cf

    w = mx.array(rng.standard_normal(2).astype(np.float32))

    def scalar2(rv):
        _, l2 = slogdet_cf(make_mat_mx(g(rv)))
        return (w * l2).sum()

    val = float((w * ld.x).sum())
    jac = np.asarray((w[None] * ld.j).sum(-1))
    lap = float((w * ld.l).sum())
    ref_v = float(scalar2(r))
    grad_f = mx.grad(scalar2)
    ref_j = np.asarray(grad_f(r))
    diag = [float(mx.grad(lambda rv, i=i: grad_f(rv)[i])(r)[i]) for i in range(N)]
    assert abs(val - ref_v) <= 1e-4 * max(1, abs(ref_v))
    assert np.abs(jac - ref_j).max() <= 2e-4 * max(1, np.abs(ref_j).max())
    assert abs(lap - float(np.sum(diag))) <= 2e-3 * max(1, abs(np.sum(diag)))


def test_signed_logsumexp_rule():
    a, g, r = make_input((6,))
    signs = mx.array(np.sign(rng.standard_normal(6)).astype(np.float32))
    out, out_sign = fl.signed_logsumexp(a, signs)

    def scalar(rv):
        x = g(rv)
        m = mx.stop_gradient(x.max())
        s = (signs * mx.exp(x - m)).sum()
        return mx.log(mx.abs(s)) + m

    val, jac, lap = float(out.x), np.asarray(out.j), float(out.l)
    ref_v = float(scalar(r))
    grad_f = mx.grad(scalar)
    ref_j = np.asarray(grad_f(r))
    diag = [float(mx.grad(lambda rv, i=i: grad_f(rv)[i])(r)[i]) for i in range(N)]
    assert abs(val - ref_v) <= 1e-5 * max(1, abs(ref_v))
    assert np.abs(jac - ref_j).max() <= 2e-4 * max(1, np.abs(ref_j).max())
    assert abs(lap - float(np.sum(diag))) <= 2e-3 * max(1, abs(np.sum(diag)))
