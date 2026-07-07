"""MinSR / SPRING natural-gradient optimizer.

References:
  MinSR:  Chen & Heyl, arXiv:2302.01941 — minimum-norm stochastic
          reconfiguration through the N x N kernel instead of the P x P
          Fisher matrix: with centered per-sample scores Obar (N x P),
          Fisher S = Obar^T Obar / N and gradient g = Obar^T eps / N, the
          damped SR update (S + lam I)^{-1} g equals (push-through identity)
              dtheta = Obar^T (Obar Obar^T / N + lam I)^{-1} eps / N.
  SPRING: Goldshlager, Abrahamsen & Lin, arXiv:2401.10190 — seed each solve
          with the momentum-carried previous update (mu ~ 0.99):
              dtheta_t = mu dtheta_{t-1}
                       + Obar^T (Obar Obar^T/N + lam I)^{-1}
                         (eps - mu Obar dtheta_{t-1}) / N
          (mu = 0 recovers MinSR).

Conventions here: Obar rows are centered per-sample d log|psi| / d theta;
eps_i = -2 (E_i - mean E) so that dtheta is a descent direction and
theta <- theta + lr * dtheta. The N x N solve runs in fp64 on the CPU
stream (tiny system, conditioning matters).
"""
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np


@dataclass
class Spring:
    lam: float = 1e-3     # damping
    mu: float = 0.99      # momentum seed (0 -> MinSR)
    lr: float = 0.02
    norm_constraint: float | None = 1e-3  # scaled-norm trust region (KFAC-style)
    _prev: dict | None = field(default=None, init=False)

    def update(self, o_bar: dict, e_loc: mx.array) -> dict:
        """One SPRING step.

        o_bar: dict of per-sample score tensors, each (N, *param_shape),
               already centered over the sample axis.
        e_loc: (N,) local energies (clipped upstream if desired).
        Returns dict of parameter updates (theta <- theta + update).
        """
        n = e_loc.shape[0]
        flat = [np.asarray(v, dtype=np.float64).reshape(n, -1) for v in o_bar.values()]
        O = np.concatenate(flat, axis=1)  # (N, P)
        e = np.asarray(e_loc, dtype=np.float64)
        eps = -2.0 * (e - e.mean())  # (N,)

        prev = self._prev
        if prev is None:
            prev_flat = np.zeros(O.shape[1])
        else:
            prev_flat = np.concatenate(
                [np.asarray(prev[k], dtype=np.float64).ravel() for k in o_bar])

        residual = eps - self.mu * (O @ prev_flat)
        kernel = O @ O.T / n + self.lam * np.eye(n)
        k = np.linalg.solve(kernel, residual) / n
        dtheta = self.mu * prev_flat + O.T @ k

        step = self.lr * dtheta
        if self.norm_constraint is not None:
            # trust region on the SR norm: scale if lr^2 * dtheta^T F dtheta
            # exceeds the constraint (KFAC/oneqmc convention)
            sq = float(step @ (O.T @ (O @ step)) / n)
            if sq > self.norm_constraint:
                step *= np.sqrt(self.norm_constraint / sq)
                dtheta = step / self.lr

        # unflatten
        self._prev = {}
        updates = {}
        off = 0
        for kname, v in o_bar.items():
            size = int(np.prod(v.shape[1:]))
            self._prev[kname] = dtheta[off:off + size].reshape(v.shape[1:])
            updates[kname] = mx.array(
                (self.lr * dtheta[off:off + size]).reshape(v.shape[1:]).astype(np.float32))
            off += size
        return updates


def minsr_direct_reference(o_bar_flat: np.ndarray, e_loc: np.ndarray,
                           lam: float) -> np.ndarray:
    """Oracle: explicit P x P Fisher solve (test use only, P small)."""
    n, p = o_bar_flat.shape
    eps = -2.0 * (e_loc - e_loc.mean())
    S = o_bar_flat.T @ o_bar_flat / n
    g = o_bar_flat.T @ eps / n
    return np.linalg.solve(S + lam * np.eye(p), g)
