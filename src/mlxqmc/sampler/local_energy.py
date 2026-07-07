"""Local energy in atomic units, mirroring oneqmc physics.py conventions.

E_L = -1/2 sum_i (lap_i log|psi| + |grad_i log|psi||^2)
      + sum_{i<j} 1/r_ij - sum_{i,I} Z_I/r_iI + sum_{I<J} Z_I Z_J / R_IJ

Potentials use oneqmc's masked rsqrt(d^2 + 1e-12) form (all-active here).
The kinetic term comes from the batched forward-Laplacian model; walker
batches are processed in chunks to bound jacobian memory.
"""
import mlx.core as mx
import numpy as np

from ..laplacian.fl_model import log_psi_fl_batched
from ..model.wavefunction import Molecule


def nuclear_energy(mol: Molecule, eps: float = 1e-12) -> float:
    """sum_{I<J} Z_I Z_J / R_IJ (physics.py: rsqrt(d^2 + eps))."""
    coords = np.asarray(mol.coords, dtype=np.float64)
    charges = np.asarray(mol.charges, dtype=np.float64)
    total = 0.0
    for i in range(len(charges)):
        for j in range(i + 1, len(charges)):
            d2 = ((coords[i] - coords[j]) ** 2).sum()
            total += charges[i] * charges[j] / np.sqrt(d2 + eps)
    return float(total)


def potential_terms(mol: Molecule, r: mx.array, eps: float = 1e-12):
    """(V_el, V_nuc) for a walker batch r (B, E, 3), oneqmc conventions."""
    e = r.shape[1]
    dee = r[:, :, None, :] - r[:, None, :, :]
    d2 = (dee * dee).sum(-1)
    tri = mx.array(np.triu(np.ones((e, e), dtype="float32"), 1))
    v_el = (tri * mx.rsqrt(d2 + eps + (1.0 - tri))).sum(axis=(-1, -2))

    den = r[:, :, None, :] - mol.coords[None, None, :, :]
    d2n = (den * den).sum(-1)  # (B, E, N)
    v_nuc = -(mol.charges[None, None, :] * mx.rsqrt(d2n + eps)).sum(axis=(-1, -2))
    return v_el, v_nuc


def local_energy_batched(params, mol: Molecule, mol_params, r: mx.array,
                         chunk: int = 64, fl_fn=None):
    """E_L for a walker batch r (B, E, 3). Returns (E_loc, stats dict).

    fl_fn: optional override of the (value, grad, lap) provider, signature
    r_chunk -> (lap (B,), grad (n, B)); used by the hydrogen-1s kinetic test.
    """
    b = r.shape[0]
    laps, grad_sqs = [], []
    for lo in range(0, b, chunk):
        rc = r[lo:lo + chunk]
        if fl_fn is None:
            _, out = log_psi_fl_batched(params, mol, mol_params, rc)
            lap, grad = out.l, out.j
        else:
            lap, grad = fl_fn(rc)
        laps.append(lap)
        grad_sqs.append((grad * grad).sum(axis=0))
        mx.eval(laps[-1], grad_sqs[-1])
    lap = mx.concatenate(laps)
    grad_sq = mx.concatenate(grad_sqs)

    e_kin = -0.5 * (lap + grad_sq)
    v_el, v_nuc = potential_terms(mol, r)
    e_nuc = nuclear_energy(mol)
    e_loc = e_kin + v_el + v_nuc + e_nuc
    stats = {"E_kin": e_kin, "V_el": v_el, "V_nuc": v_nuc, "E_nuc": e_nuc}
    return e_loc, stats
