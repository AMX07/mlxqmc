"""Single-molecule VMC fine-tuning loop (Phase 5).

Trainables: the x-dependent network weights (elec_transformer subtree) plus
the cached per-geometry mol_params as leaf arrays (exact for a fixed
geometry — the same boundary oneqmc uses for fine-tuning).

Each step: decorrelate walkers with the current wavefunction, compute local
energies (forward-Laplacian, no parameter gradients), clip, then apply the
VMC gradient g = 2 E[(E_clip - mean) grad_theta log|psi|] via a surrogate
loss. The optimizer (Adam or SPRING) is pluggable.
"""
from dataclasses import dataclass, field
from typing import Callable

import mlx.core as mx
import numpy as np

from ..laplacian.fl_model import log_psi_fl_batched
from ..model.batched import log_psi_batched
from ..model.wavefunction import Molecule
from ..sampler.local_energy import nuclear_energy, potential_terms
from .vmc import clip_local_energies


def split_trainable(params: dict) -> tuple[dict, dict]:
    """(trainable x-dependent subtree, frozen rest) of the weight dict."""
    train = {k: v for k, v in params.items()
             if k.startswith("orbformer_se/elec_transformer")}
    frozen = {k: v for k, v in params.items() if k not in train}
    return train, frozen


@dataclass
class VMCTrainer:
    mol: Molecule
    params: dict          # full weight dict (frozen ones just ride along)
    mol_params: dict
    n_walkers: int = 512
    decorr: int = 10
    clip_width: float = 5.0
    target_acceptance: float = 0.57
    tau: float = 0.5
    seed: int = 0
    _key: mx.array = field(init=False)

    def __post_init__(self):
        self._key = mx.random.key(self.seed)
        self.train_net, self.frozen_net = split_trainable(self.params)

    # -- sampling ---------------------------------------------------------
    def _split(self, n):
        keys = mx.random.split(self._key, n + 1)
        self._key = keys[0]
        return keys[1:]

    def _log_prob(self, r):
        net = {**self.train_net, **self.frozen_net}
        _, log = log_psi_batched(net, self.mol, self.mol_params, r)
        return 2.0 * log

    def decorrelate(self, r, log_prob=None):
        if log_prob is None:
            log_prob = self._log_prob(r)
        acc_sum = 0.0
        for _ in range(self.decorr):
            k1, k2 = self._split(2)
            r_new = r + self.tau * mx.random.normal(r.shape, key=k1)
            lp_new = self._log_prob(r_new)
            accept = (lp_new - log_prob) > mx.log(
                mx.random.uniform(shape=(r.shape[0],), key=k2))
            r = mx.where(accept[:, None, None], r_new, r)
            log_prob = mx.where(accept, lp_new, log_prob)
            acc = float(accept.mean())
            acc_sum += acc
            self.tau *= max(acc, 0.05) / self.target_acceptance
        mx.eval(r, log_prob)
        return r, log_prob, acc_sum / self.decorr

    # -- energy + gradient --------------------------------------------------
    def local_energies(self, r, chunk=256):
        net = {**self.train_net, **self.frozen_net}
        laps, grad_sqs = [], []
        for lo in range(0, r.shape[0], chunk):
            _, out = log_psi_fl_batched(net, self.mol, self.mol_params, r[lo:lo + chunk])
            laps.append(out.l)
            grad_sqs.append((out.j * out.j).sum(axis=0))
            mx.eval(laps[-1], grad_sqs[-1])
        e_kin = -0.5 * (mx.concatenate(laps) + mx.concatenate(grad_sqs))
        v_el, v_nuc = potential_terms(self.mol, r)
        return e_kin + v_el + v_nuc + nuclear_energy(self.mol)

    def gradients(self, r, e_loc):
        """(grads_net, grads_mol, per-sample weights) for the VMC gradient."""
        e_clip = clip_local_energies(e_loc, self.clip_width)
        w = mx.stop_gradient(2.0 * (e_clip - e_clip.mean()) / e_clip.shape[0])

        def surrogate(train_net, train_mol):
            net = {**train_net, **self.frozen_net}
            _, log = log_psi_batched(net, self.mol, train_mol, r)
            return (w * log).sum()

        grads_net, grads_mol = mx.grad(surrogate, argnums=(0, 1))(
            self.train_net, self.mol_params)
        return grads_net, grads_mol, w

    def step(self, r, update_fn: Callable):
        """One VMC step; update_fn applies (grads_net, grads_mol) in place."""
        r, log_prob, acc = self.decorrelate(r)
        e_loc = self.local_energies(r)
        grads_net, grads_mol, _ = self.gradients(r, e_loc)
        update_fn(grads_net, grads_mol)
        mx.eval(*self.train_net.values(), *self.mol_params.values())
        e_np = np.asarray(e_loc, dtype=np.float64)
        return r, {"E": e_np.mean(), "E_var": e_np.var(), "acc": acc,
                   "tau": self.tau}
