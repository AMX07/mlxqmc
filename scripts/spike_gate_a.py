"""Gate A feasibility spikes for MLX.

1. Per-sample parameter gradients via mx.vmap(mx.grad(...)) vs finite differences.
2. Exact Laplacian via nested AD vs finite differences; wall-clock vs input dim.
3. Batched slogdet route (LU on CPU stream with pivot-sign bookkeeping) vs numpy.

Run: .venv-mlx/bin/python scripts/spike_gate_a.py
"""
import time

import mlx.core as mx
import numpy as np

rng = np.random.default_rng(42)
PASS = True


def report(name, ok, detail):
    global PASS
    PASS = PASS and ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------------
# Spike 1: per-sample gradients on a 3-layer MLP, batch 256
# ---------------------------------------------------------------------------
def spike1():
    din, dh, dout, batch = 8, 16, 1, 256
    params = {
        "w1": mx.array(rng.standard_normal((din, dh)).astype(np.float32) / np.sqrt(din)),
        "b1": mx.zeros((dh,)),
        "w2": mx.array(rng.standard_normal((dh, dh)).astype(np.float32) / np.sqrt(dh)),
        "b2": mx.zeros((dh,)),
        "w3": mx.array(rng.standard_normal((dh, dout)).astype(np.float32) / np.sqrt(dh)),
        "b3": mx.zeros((dout,)),
    }
    x = mx.array(rng.standard_normal((batch, din)).astype(np.float32))

    def f_single(params, xi):
        h = mx.tanh(xi @ params["w1"] + params["b1"])
        h = mx.tanh(h @ params["w2"] + params["b2"])
        return (h @ params["w3"] + params["b3"]).squeeze()

    grad_f = mx.grad(f_single, argnums=0)
    per_sample = mx.vmap(grad_f, in_axes=(None, 0))(params, x)
    mx.eval(per_sample)

    # check a few samples & parameters against central finite differences (fp32)
    eps = 1e-2
    max_rel = 0.0
    for si in [0, 100, 255]:
        for pname in ["w1", "w3", "b2"]:
            p = np.asarray(params[pname]).copy()
            idx = tuple(0 for _ in p.shape)
            pp, pm = p.copy(), p.copy()
            pp[idx] += eps
            pm[idx] -= eps
            fp = float(f_single({**params, pname: mx.array(pp)}, x[si]))
            fm = float(f_single({**params, pname: mx.array(pm)}, x[si]))
            fd = (fp - fm) / (2 * eps)
            ad = float(np.asarray(per_sample[pname])[si][idx])
            denom = max(abs(fd), 1e-4)
            max_rel = max(max_rel, abs(ad - fd) / denom)
    report("spike1 per-sample grads", max_rel < 2e-2,
           f"vmap(grad) shape w1: {per_sample['w1'].shape}, max rel err vs FD = {max_rel:.2e}")

    t0 = time.perf_counter()
    for _ in range(10):
        ps = mx.vmap(grad_f, in_axes=(None, 0))(params, x)
        mx.eval(ps)
    print(f"        per-sample grads batch=256: {(time.perf_counter()-t0)/10*1e3:.2f} ms/iter")


# ---------------------------------------------------------------------------
# Spike 2: exact Laplacian via nested AD
# ---------------------------------------------------------------------------
def laplacian_nested(f, x):
    """Sum of Hessian diagonal via jvp-of-grad (forward-over-reverse)."""
    n = x.shape[0]
    grad_f = mx.grad(f)
    total = mx.zeros(())
    for i in range(n):
        e = mx.zeros((n,))
        e[i] = 1.0
        _, dgrad = mx.jvp(grad_f, [x], [e])
        total = total + dgrad[0][i]
    return total


def spike2():
    for din in [3, 12, 30]:
        dh = 32
        w1_np = (rng.standard_normal((din, dh)) / np.sqrt(din)).astype(np.float32)
        w2_np = (rng.standard_normal((dh, dh)) / np.sqrt(dh)).astype(np.float32)
        w1, w2 = mx.array(w1_np), mx.array(w2_np)

        def f(x):
            return mx.logsumexp(mx.tanh(mx.tanh(x @ w1) @ w2))

        # fp64 numpy oracle of the same function (fp32 FD is too noisy for
        # second derivatives: eps^2 ~ 1e-3 divides fp32 rounding noise)
        def f64(x):
            h = np.tanh(np.tanh(x @ w1_np.astype(np.float64)) @ w2_np.astype(np.float64))
            m = h.max()
            return m + np.log(np.exp(h - m).sum())

        x0_np = rng.standard_normal((din,)).astype(np.float32)
        x0 = mx.array(x0_np)
        t0 = time.perf_counter()
        lap = float(laplacian_nested(f, x0))
        dt = time.perf_counter() - t0

        eps = 1e-4
        x64 = x0_np.astype(np.float64)
        f0 = f64(x64)
        lap_fd = 0.0
        for i in range(din):
            xp, xm = x64.copy(), x64.copy()
            xp[i] += eps
            xm[i] -= eps
            lap_fd += (f64(xp) - 2 * f0 + f64(xm)) / eps**2
        rel = abs(lap - lap_fd) / max(abs(lap_fd), 1e-3)
        report(f"spike2 laplacian d={din}", rel < 5e-2,
               f"nested-AD={lap:.5f} FD64={lap_fd:.5f} rel={rel:.2e} ({dt*1e3:.1f} ms)")


# ---------------------------------------------------------------------------
# Spike 3: batched slogdet via LU on CPU stream
# ---------------------------------------------------------------------------
def slogdet_mlx(x, stream=mx.cpu):
    """(sign, logabsdet) for a batch of square matrices via LU on CPU stream."""
    LU, pivots = mx.linalg.lu_factor(x, stream=stream)
    diag = mx.diagonal(LU, axis1=-2, axis2=-1)
    logabs = mx.log(mx.abs(diag)).sum(-1)
    sign_diag = mx.prod(mx.sign(diag), axis=-1)
    # permutation parity from pivot vector (vectorized in numpy)
    pv = np.asarray(pivots)
    n = x.shape[-1]
    batch = pv.reshape(-1, pv.shape[-1])
    parity = np.ones(batch.shape[0], dtype=np.float32)
    perm = np.tile(np.arange(n), (batch.shape[0], 1))
    for i in range(batch.shape[-1]):
        p = batch[:, i]
        rows = np.arange(batch.shape[0])
        swap = perm[rows, i] != perm[rows, p]
        parity[swap] *= -1
        tmp = perm[rows, i].copy()
        perm[rows, i] = perm[rows, p]
        perm[rows, p] = tmp
    parity = parity.reshape(pv.shape[:-1])
    return sign_diag * mx.array(parity), logabs


def spike3():
    for n in [16, 48]:
        mats = rng.standard_normal((1024, n, n)).astype(np.float32)
        ref_sign, ref_logdet = np.linalg.slogdet(mats.astype(np.float64))
        x = mx.array(mats)
        t0 = time.perf_counter()
        sign, logdet = slogdet_mlx(x)
        mx.eval(sign, logdet)
        dt = time.perf_counter() - t0
        err = np.abs(np.asarray(logdet) - ref_logdet.astype(np.float32)).max()
        sign_ok = bool((np.asarray(sign) == ref_sign).all())
        report(f"spike3 slogdet n={n}", sign_ok and err < 1e-2,
               f"max|dlogdet|={err:.2e}, signs {'exact' if sign_ok else 'MISMATCH'}, "
               f"{dt*1e3:.1f} ms / 1024 mats (cpu stream)")


if __name__ == "__main__":
    spike1()
    spike2()
    spike3()
    print()
    print("GATE A:", "GO" if PASS else "NO-GO")
    raise SystemExit(0 if PASS else 1)
