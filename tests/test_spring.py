"""P5b oracle: the MinSR N x N route matches the explicit P x P Fisher solve
to 1e-4 on a tiny problem, and the SPRING momentum recursion is consistent.
"""
import mlx.core as mx
import numpy as np

from mlxqmc.optim.spring import Spring, minsr_direct_reference

rng = np.random.default_rng(11)


def make_problem(n=64, p=40):
    O = rng.standard_normal((n, p))
    O = O - O.mean(axis=0)  # centered scores
    e = rng.standard_normal(n) * 0.1 - 1.0
    return O, e


def test_minsr_matches_fisher_solve():
    O, e = make_problem()
    lam = 1e-3
    opt = Spring(lam=lam, mu=0.0, lr=1.0, norm_constraint=None)
    upd = opt.update({"w": mx.array(O.astype(np.float32))}, mx.array(e.astype(np.float32)))
    got = np.asarray(upd["w"], dtype=np.float64)
    want = minsr_direct_reference(O, e, lam)
    rel = np.abs(got - want).max() / np.abs(want).max()
    assert rel <= 1e-4, rel


def test_spring_momentum_recursion():
    """After two steps, the update matches the hand-evaluated recursion."""
    O1, e1 = make_problem()
    O2, e2 = make_problem()
    lam, mu, n = 1e-3, 0.9, O1.shape[0]

    opt = Spring(lam=lam, mu=mu, lr=1.0, norm_constraint=None)
    u1 = np.asarray(opt.update({"w": mx.array(O1.astype(np.float32))},
                               mx.array(e1.astype(np.float32))), dtype=object)
    got2 = np.asarray(opt.update({"w": mx.array(O2.astype(np.float32))},
                                 mx.array(e2.astype(np.float32)))["w"], dtype=np.float64)

    def solve(O, eps):
        return np.linalg.solve(O @ O.T / n + lam * np.eye(n), eps) / n

    d1 = O1.T @ solve(O1, -2 * (e1 - e1.mean()))
    resid = -2 * (e2 - e2.mean()) - mu * (O2 @ d1)
    d2 = mu * d1 + O2.T @ solve(O2, resid)
    assert np.abs(got2 - d2).max() / np.abs(d2).max() <= 1e-4


def test_minsr_equals_sr_when_underdamped():
    """With generous damping the two solves agree even for ill-conditioned O."""
    O, e = make_problem(n=32, p=500)  # P > N: minimum-norm regime
    lam = 1e-2
    opt = Spring(lam=lam, mu=0.0, lr=1.0, norm_constraint=None)
    got = np.asarray(opt.update({"w": mx.array(O.astype(np.float32))},
                                mx.array(e.astype(np.float32)))["w"], dtype=np.float64)
    want = minsr_direct_reference(O, e, lam)
    assert np.abs(got - want).max() / np.abs(want).max() <= 1e-3
