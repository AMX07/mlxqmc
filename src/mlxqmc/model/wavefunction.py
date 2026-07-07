"""Orbformer log-wavefunction assembly (x-dependent path, v0).

log_psi(params, mol, mol_params, r) -> (sign, log|psi|)

The x-independent modules (Orbital Generator, Nuclei MPNN) are NOT ported;
their outputs enter through `mol_params`, the per-geometry cache produced by
the JAX reference via return_finetune_params=True (7 tensors, see
PORTING_NOTES.md). All electrons and nuclei are active (no masking).
"""
import math
from dataclasses import dataclass

import mlx.core as mx

from .geom import pairwise_diffs, triu_mask
from .layers import softplus
from .slogdet import slogdet, to_f32, to_f64
from .transformer import electron_transformer

N_DETERMINANTS = 16


@dataclass
class Molecule:
    """Static molecule description (all-active, single geometry)."""

    coords: mx.array   # (N, 3) nuclear coordinates, bohr
    charges: mx.array  # (N,)
    n_up: int
    n_down: int

    @property
    def n_elec(self) -> int:
        return self.n_up + self.n_down


def spins_of(mol: Molecule) -> mx.array:
    return mx.concatenate([mx.ones(mol.n_up), -mx.ones(mol.n_down)])


def evaluate_se_envelope(diffs_xyz, coef, exponents):
    """Port of oneqmc evaluate_se_envelope, unmasked.

    diffs_xyz: (E_s, N, 3) electron-nucleus differences for one spin sector
    coef: (n_orb, N, n_env, n_det)
    exponents: (1, N, n_env)   [leading placeholder determinant dim]
    returns: (n_det, E_s, n_orb)
    """
    r = mx.sqrt((diffs_xyz * diffs_xyz).sum(-1) + 1e-26)  # (E_s, N), oneqmc norm eps
    # oneqmc's exponents carry a size-1 placeholder determinant dim which JAX
    # einsum broadcasts against n_det; contract without it instead.
    zeta = exponents[0]  # (N, n_env)
    expo = mx.exp(-zeta[None] * r[..., None])  # (E_s, N, n_env)
    return mx.einsum("ojkd,ijk->dio", coef, expo)


def jastrow_factor(r, spins, alphas):
    """Cusp-type double-exponential Jastrow (masked_jastrow_factor, unmasked).

    Uses a full pairwise matrix with a constant strict-upper-triangle mask
    instead of index gathering: MLX's gather has no forward-mode rule for its
    backward scatter, which would break the nested-AD Laplacian oracle.
    """
    alpha_par = softplus(alphas[0])
    alpha_anti = softplus(alphas[1])
    diffs = r[:, None, :] - r[None, :, :]
    dists = mx.sqrt((diffs * diffs).sum(-1) + 1e-26)  # oneqmc eps inside sqrt
    anti = (spins[:, None] != spins[None, :]).astype(dists.dtype)
    tri = triu_mask(r.shape[0])
    j_par = (-0.25 * alpha_par * mx.exp(-dists / alpha_par) * (1 - anti) * tri).sum()
    j_anti = (-0.5 * alpha_anti * mx.exp(-dists / alpha_anti) * anti * tri).sum()
    return j_par + j_anti


def orbitals(params, mol: Molecule, mol_params, r):
    """Full (n_det, E, E) orbital matrices: envelopes x projected transformer feats."""
    n_up = mol.n_up
    en_diffs = r[:, None, :] - mol.coords[None, :, :]  # (E, N, 3)

    up_mos = evaluate_se_envelope(
        en_diffs[:n_up], mol_params["se_envelope_up_feature_selector"],
        mol_params["exponents"],
    )
    down_mos = evaluate_se_envelope(
        en_diffs[n_up:], mol_params["se_envelope_down_feature_selector"],
        mol_params["exponents"],
    )

    feats = electron_transformer(
        params, r, mol.coords, mol_params["nuc_feats"], spins_of(mol)
    )

    def project(f, coef):
        # f: (E_s, 256); coef: (256, n_det * n_orb) -> (n_det, E_s, n_orb)
        proj = (f @ coef).reshape(f.shape[0], mol.n_elec, N_DETERMINANTS)
        return proj.transpose(2, 0, 1)

    up_mos = up_mos * project(feats[:n_up], mol_params["final_linear_up"])
    down_mos = down_mos * project(feats[n_up:], mol_params["final_linear_down"])
    return mx.concatenate([up_mos, down_mos], axis=-2)  # (n_det, E, E)


def signed_logsumexp(logs, signs):
    """logsumexp with signs: log|sum_i s_i e^{l_i}|, sign of the sum."""
    m = mx.max(logs, axis=-1, keepdims=True)
    s = (signs * mx.exp(logs - m)).sum(-1)
    return mx.log(mx.abs(s)) + m.squeeze(-1), mx.sign(s)


def log_psi(params, mol: Molecule, mol_params, r):
    """r: (E, 3) -> (sign, log|psi|), both scalars.

    The determinant block runs in fp64 on the CPU stream: near-singular
    determinants (cond ~1e6) otherwise amplify fp32 arithmetic into ~5e-3
    relative gradient error. Matrices are tiny, cost is negligible.
    """
    mos = orbitals(params, mol, mol_params, r)
    with mx.stream(mx.cpu):
        mos64 = to_f64(mos)
        det_signs, det_logs = slogdet(mos64)
        slater_sum, sign = signed_logsumexp(det_logs, det_signs)
        slater_sum = to_f32(slater_sum)
        sign = sign.astype(mx.float32)
    jastrow = jastrow_factor(r, spins_of(mol), mol_params["jastrow_alphas"])
    return mx.stop_gradient(sign), slater_sum + jastrow
