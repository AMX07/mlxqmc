"""P3c acceptance: end-to-end forward-Laplacian matches folx fixtures at the
3a tolerances, and is >=50x faster than the reverse-over-reverse oracle on CH4.
"""
import time

import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.laplacian.fl_model import log_psi_fl
from mlxqmc.laplacian.oracle import per_electron_laplacian_oracle

N_CHECK = 16


def rel_err(got, want, floor):
    got = np.asarray(got, dtype=np.float64)
    return np.abs(got - want) / np.maximum(np.abs(want), floor)


def test_fl_matches_folx(case, params):
    grad_errs, lap_errs = [], []
    for i in range(min(N_CHECK, len(case.electrons))):
        r = mx.array(case.electrons[i]).reshape(-1)
        sign, out = log_psi_fl(params, case.mol, case.mol_params, r)
        log = float(out.x)
        grad = np.asarray(out.j)
        lap = float(out.l)

        want_log = case.data["log_psi"][i]
        want_grad = case.data["grad_log_psi"][i]
        want_lap = case.data["folx_lap"][i]

        assert abs(log - want_log) <= max(1e-4, 2 * (case.noise_floor("log_psi") or 0))
        assert int(sign) == int(case.data["sign"][i])
        grad_errs.append(rel_err(grad, want_grad, np.abs(want_grad).max() * 1e-2))
        lap_errs.append(rel_err(lap, want_lap, max(abs(want_lap) * 1e-2, 1e-3)))

    g = np.concatenate([e.ravel() for e in grad_errs])
    l = np.array(lap_errs)
    print(f"{case.name}/fl_grad rel: max={g.max():.3e} mean={g.mean():.3e}")
    print(f"{case.name}/fl_lap rel: max={l.max():.3e} mean={l.mean():.3e}")
    assert g.max() <= 1e-3
    assert l.max() <= 1e-2


@pytest.mark.benchmark
def test_fl_speedup_on_ch4(case, params):
    if case.name != "ch4":
        return
    r = mx.array(case.electrons[0]).reshape(-1)

    def run_oracle():
        lap, grad = per_electron_laplacian_oracle(params, case.mol, case.mol_params, r)
        mx.eval(lap, grad)

    def fl_fn(rr):
        sign, out = log_psi_fl(params, case.mol, case.mol_params, rr)
        return out.x, out.j, out.l

    run_fl = mx.compile(fl_fn)  # production path is compiled

    run_oracle()
    for _ in range(3):
        mx.eval(*run_fl(r))  # warm up / compile

    t_oracle = []
    for _ in range(5):
        t0 = time.perf_counter()
        run_oracle()
        t_oracle.append(time.perf_counter() - t0)
    t_oracle = sorted(t_oracle)[2]

    t_fl = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(10):
            mx.eval(*run_fl(r))
        t_fl.append((time.perf_counter() - t0) / 10)
    t_fl = sorted(t_fl)[2]

    speedup = t_oracle / t_fl
    print(f"ch4 oracle: {t_oracle*1e3:.1f} ms, FL: {t_fl*1e3:.1f} ms, speedup: {speedup:.1f}x")
    assert speedup >= 50.0, f"only {speedup:.1f}x speedup, need >=50x"
