"""Metropolis-Hastings sampler for |psi|^2, mirroring oneqmc defaults.

oneqmc conventions replicated (samplers.py):
  - all-electron Gaussian proposals r' = r + tau * N(0, I)
  - acceptance log-prob 2*(log|psi'| - log|psi|)
  - step-size adaptation toward target_acceptance = 0.57 (NOT 0.5; the
    oneqmc default wins over SPEC.md): tau *= max(acceptance, 0.05) / 0.57
  - decorrelation: keep every `decorr`-th sample (LAC config: 60)
"""
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from ..model.batched import log_psi_batched
from ..model.wavefunction import Molecule


def init_walkers(mol: Molecule, n_walkers: int, seed: int = 0,
                 sigma: float = 0.8) -> mx.array:
    """Electrons assigned to nuclei by charge (alternating spin), Gaussian
    spread — same recipe as the fixture generator."""
    rng = np.random.default_rng(seed)
    charges = np.asarray(mol.charges).astype(int)
    coords = np.asarray(mol.coords)
    owners = np.concatenate([[k] * z for k, z in enumerate(charges)])
    up_idx, down_idx = owners[0::2], owners[1::2]
    assert len(up_idx) == mol.n_up and len(down_idx) == mol.n_down
    order = np.concatenate([up_idx, down_idx])
    r = coords[order][None] + sigma * rng.standard_normal(
        (n_walkers, len(order), 3))
    return mx.array(r.astype(np.float32))


@dataclass
class MetropolisSampler:
    params: dict
    mol: Molecule
    mol_params: dict
    tau: float = 1.0
    target_acceptance: float = 0.57
    seed: int = 0
    _key: mx.array = field(init=False)

    def __post_init__(self):
        self._key = mx.random.key(self.seed)

    def _split(self, n=2):
        keys = mx.random.split(self._key, n + 1)
        self._key = keys[0]
        return keys[1:]

    def log_prob(self, r):
        _, log = log_psi_batched(self.params, self.mol, self.mol_params, r)
        return 2.0 * log

    def step(self, r, log_prob):
        """One all-electron Metropolis step for the whole walker batch."""
        k_prop, k_acc = self._split(2)
        r_new = r + self.tau * mx.random.normal(r.shape, key=k_prop)
        log_prob_new = self.log_prob(r_new)
        log_u = mx.log(mx.random.uniform(shape=(r.shape[0],), key=k_acc))
        accept = (log_prob_new - log_prob) > log_u
        r = mx.where(accept[:, None, None], r_new, r)
        log_prob = mx.where(accept, log_prob_new, log_prob)
        acceptance = accept.mean()
        # oneqmc: tau /= target / max(acceptance, 0.05)
        self.tau = float(self.tau * mx.maximum(acceptance, 0.05)
                         / self.target_acceptance)
        return r, log_prob, float(acceptance)

    def run(self, r, n_steps, decorr=1):
        """n_steps outer iterations of `decorr` Metropolis steps each;
        yields (r, log_prob, acceptance) after each outer iteration."""
        log_prob = self.log_prob(r)
        for _ in range(n_steps):
            acc = 0.0
            for _ in range(decorr):
                r, log_prob, a = self.step(r, log_prob)
                acc += a
            yield r, log_prob, acc / decorr
