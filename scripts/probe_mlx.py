"""Probe MLX capabilities for capability_report.md.

Run: .venv-mlx/bin/python scripts/probe_mlx.py
"""
import time
import traceback

import mlx.core as mx
import numpy as np

print(f"MLX version: {mx.__version__}")
print(f"default device: {mx.default_device()}")
print(f"metal available: {mx.metal.is_available()}")
print()

rng = np.random.default_rng(0)


def probe_op(name, fn, cpu_only_check=True):
    """Try op on GPU stream, then CPU stream. Report."""
    results = {}
    for dev_name, dev in [("gpu", mx.gpu), ("cpu", mx.cpu)]:
        try:
            out = fn(dev)
            if isinstance(out, tuple):
                for o in out:
                    mx.eval(o)
            else:
                mx.eval(out)
            results[dev_name] = "OK"
        except Exception as e:
            msg = str(e).split("\n")[0][:100]
            results[dev_name] = f"FAIL: {msg}"
    print(f"  {name:20s} gpu: {results['gpu']:60s} cpu: {results['cpu']}")
    return results


print("== mx.linalg ops (4x4 batch of 8) ==")
a_np = rng.standard_normal((8, 4, 4))
a_spd_np = np.einsum("bij,bkj->bik", a_np, a_np) + 4 * np.eye(4)

ops = {
    "det": lambda d: mx.linalg.det(mx.array(a_np), stream=d),
    "inv": lambda d: mx.linalg.inv(mx.array(a_np), stream=d),
    "solve": lambda d: mx.linalg.solve(mx.array(a_np), mx.array(a_np[..., :1]), stream=d),
    "solve_triangular": lambda d: mx.linalg.solve_triangular(
        mx.array(np.tril(a_spd_np)), mx.array(a_np[..., :1]), upper=False, stream=d),
    "cholesky": lambda d: mx.linalg.cholesky(mx.array(a_spd_np), stream=d),
    "qr": lambda d: mx.linalg.qr(mx.array(a_np), stream=d),
    "svd": lambda d: mx.linalg.svd(mx.array(a_np), stream=d),
    "eigh": lambda d: mx.linalg.eigh(mx.array(a_spd_np), stream=d),
    "lu": lambda d: mx.linalg.lu(mx.array(a_np), stream=d),
    "lu_factor": lambda d: mx.linalg.lu_factor(mx.array(a_np), stream=d),
}
for name in ["slogdet"]:
    exists = hasattr(mx.linalg, name)
    print(f"  {name:20s} exists: {exists}")
for name, fn in ops.items():
    if not hasattr(mx.linalg, name.split("(")[0]):
        print(f"  {name:20s} DOES NOT EXIST")
        continue
    probe_op(name, fn)

print()
print("== transforms ==")
for name in ["vmap", "grad", "value_and_grad", "jvp", "vjp", "custom_function", "compile"]:
    print(f"  mx.{name:18s} exists: {hasattr(mx, name)}")
print(f"  mx.fast.metal_kernel exists: {hasattr(mx.fast, 'metal_kernel')}")

print()
print("== vmap-of-grad smoke ==")
try:
    def f(x):
        return (mx.tanh(x) ** 2).sum()
    g = mx.vmap(mx.grad(f))
    out = g(mx.array(rng.standard_normal((4, 3)).astype(np.float32)))
    mx.eval(out)
    print("  vmap(grad(f)) works, output shape", out.shape)
except Exception:
    print("  vmap(grad(f)) FAILED:")
    traceback.print_exc()

print()
print("== grad-of-grad smoke ==")
try:
    def f1(x):
        return mx.logsumexp(mx.tanh(x @ mx.ones((3, 5))))
    def d2(x, i):
        gi = lambda y: mx.grad(f1)(y)[i]
        return mx.grad(gi)(x)[i]
    x0 = mx.array(rng.standard_normal((3,)).astype(np.float32))
    vals = [d2(x0, i) for i in range(3)]
    mx.eval(*vals)
    print("  nested grad works:", [float(v) for v in vals])
except Exception:
    print("  nested grad FAILED:")
    traceback.print_exc()

print()
print("== batched slogdet-equivalent benchmark (1024 matrices) ==")
for n in [16, 48]:
    mats = rng.standard_normal((1024, n, n)).astype(np.float32)
    ref_sign, ref_logdet = np.linalg.slogdet(mats.astype(np.float64))
    for dev_name, dev in [("gpu", mx.gpu), ("cpu", mx.cpu)]:
        try:
            x = mx.array(mats)
            # via LU if available, else det->log|det| unstable; try lu_factor
            def slogdet_lu(x, stream):
                LU, pivots = mx.linalg.lu_factor(x, stream=stream)
                diag = mx.diagonal(LU, axis1=-2, axis2=-1)
                logabs = mx.log(mx.abs(diag)).sum(-1)
                sign_diag = mx.prod(mx.sign(diag), axis=-1)
                # permutation parity from pivots
                pv = np.asarray(pivots)
                parity = np.ones(pv.shape[0], dtype=np.float32)
                for b in range(pv.shape[0]):
                    perm = np.arange(x.shape[-1])
                    for i, p in enumerate(pv[b]):
                        if perm[i] != perm[p]:
                            perm[[i, p]] = perm[[p, i]]
                            parity[b] *= -1
                return sign_diag * mx.array(parity), logabs
            t0 = time.perf_counter()
            sign, logdet = slogdet_lu(x, dev)
            mx.eval(sign, logdet)
            t1 = time.perf_counter()
            err = np.abs(np.asarray(logdet) - ref_logdet).max()
            sign_ok = (np.asarray(sign) == ref_sign).all()
            print(f"  n={n:3d} {dev_name}: {1e3*(t1-t0):8.2f} ms  max|dlogdet|={err:.2e}  signs {'OK' if sign_ok else 'MISMATCH'}")
        except Exception as e:
            print(f"  n={n:3d} {dev_name}: FAIL {str(e).splitlines()[0][:80]}")
