"""Batched value-only forward pass (sampling path).

Mirrors wavefunction.py/transformer.py with a leading walker-batch axis B.
mx.vmap cannot be used because MLX 0.31.2 ignores custom_function .vmap
rules (see PORTING_NOTES.md); slogdet is natively batched anyway.
Parity-tested against the per-config forward in tests/test_batched_model.py.
"""
import math

import mlx.core as mx
import numpy as np

from .layers import layer_norm, linear, log_sigmoid, softplus
from .slogdet import slogdet, to_f32, to_f64
from .transformer import (
    KQ_DIM,
    NUM_FEATS,
    NUM_FEATURIZATION_HEADS,
    NUM_HEADS,
    NUM_LAYERS,
    PREFIX,
    featurize_real_space_vector,
)
from .wavefunction import Molecule, N_DETERMINANTS, signed_logsumexp, spins_of


def electron_transformer_batched(params, r, nuc_coords, nuc_feats, spins):
    """r: (B, E, 3) -> (B, E, 256)."""
    b, e = r.shape[0], r.shape[1]
    p = f"{PREFIX}/~build_feature_matrix"

    xyz = r[:, :, None, :] - nuc_coords[None, None, :, :]  # (B, E, N, 3)
    proj = linear(params, f"{PREFIX}/~featurize_diffs/multi_dim_linear/linear", nuc_feats)
    proj_matrix = proj.reshape(nuc_feats.shape[0], 6, 3)
    proj_xyz = (proj_matrix[None, None] @ xyz[..., None]).squeeze(-1) / math.sqrt(3)
    en_edge = featurize_real_space_vector(
        xyz, sigmoid_shifts=[2, 4], projected_xyz=proj_xyz, exp_scales=[1, 3])
    en_edge = linear(params, f"{p}/en_edge_fc", en_edge)  # (B, E, N, 256)

    spin_idx = ((spins + 1) / 2).astype(mx.int32)
    recv = params[f"{p}/spin_repr/embeddings"][spin_idx] / math.sqrt(2)
    snd = linear(params, f"{p}/sender_nuc_fc", nuc_feats) / math.sqrt(2)
    gate = mx.sigmoid(recv[:, None, :] + snd[None, :, :])  # (E, N, 256)
    en_feats = en_edge * gate

    en_feats = en_feats.reshape(b, e, -1, NUM_FEATURIZATION_HEADS,
                                NUM_FEATS // NUM_FEATURIZATION_HEADS)
    headed = layer_norm(en_feats.sum(axis=2), eps=1.0)
    feats = linear(params, f"{PREFIX}/e_encoder",
                   layer_norm(headed.reshape(b, e, NUM_FEATS), eps=1e-2))

    dee = r[:, :, None, :] - r[:, None, :, :]
    ee_dists = mx.sqrt((dee * dee).sum(-1) + 1e-10)  # (B, E, E)

    for i in range(NUM_LAYERS):
        block = f"{PREFIX}/transformer_block" + ("" if i == 0 else f"_{i}")
        pb = f"{block}/masked_mh_self_attention"
        x = layer_norm(feats, eps=1e-2)
        q = linear(params, f"{pb}/queries/linear", x).reshape(b, e, NUM_HEADS, KQ_DIM)
        q = q / math.sqrt(KQ_DIM)
        k = linear(params, f"{pb}/keys/linear", x).reshape(b, e, NUM_HEADS, KQ_DIM)
        v = linear(params, f"{pb}/values/linear", x).reshape(b, e, NUM_HEADS, KQ_DIM)
        gate_r = linear(params, f"{pb}/receiver_gate/linear", x).reshape(
            b, e, NUM_HEADS, KQ_DIM)

        edges1 = ee_dists[..., None]  # (B, E, E, 1)
        scaled = edges1 @ params[f"{pb}/edge_scale/w"]  # (B, E, E, H)
        bias = -mx.abs(scaled) + log_sigmoid(8.0 - edges1)

        logits = mx.einsum("bqhc,bkhc->bqkh", q, k) + bias
        attn = mx.softmax(logits, axis=-2)
        out = mx.einsum("bqkh,bkhf->bqhf", attn, v)
        out = out * mx.sigmoid(gate_r)
        out = linear(params, f"{pb}/linear", out.reshape(b, e, NUM_FEATS))
        feats = feats + out

        h = layer_norm(feats, eps=1e-2)
        h = mx.tanh(linear(params, f"{block}/transformer_dense/decoder", h))
        feats = feats + h
    return feats


def log_psi_batched(params, mol: Molecule, mol_params, r):
    """r: (B, E, 3) -> (sign (B,), log|psi| (B,))."""
    b, e, n_up = r.shape[0], mol.n_elec, mol.n_up
    spins = spins_of(mol)

    en_diffs = r[:, :, None, :] - mol.coords[None, None, :, :]  # (B, E, N, 3)
    r_en = mx.sqrt((en_diffs * en_diffs).sum(-1) + 1e-26)  # (B, E, N)
    zeta = mol_params["exponents"][0]  # (N, K)

    def envelope(r_slice, coef):
        expo = mx.exp(-zeta[None, None] * r_slice[..., None])  # (B, E_s, N, K)
        return mx.einsum("ojkd,bijk->bdio", coef, expo)

    env_up = envelope(r_en[:, :n_up], mol_params["se_envelope_up_feature_selector"])
    env_down = envelope(r_en[:, n_up:], mol_params["se_envelope_down_feature_selector"])

    feats = electron_transformer_batched(params, r, mol.coords,
                                         mol_params["nuc_feats"], spins)

    def project(f, coef):
        proj = (f @ coef).reshape(b, f.shape[1], e, N_DETERMINANTS)
        return proj.transpose(0, 3, 1, 2)  # (B, D, E_s, n_orb)

    mos = mx.concatenate([
        env_up * project(feats[:, :n_up], mol_params["final_linear_up"]),
        env_down * project(feats[:, n_up:], mol_params["final_linear_down"]),
    ], axis=-2)  # (B, D, E, E)

    with mx.stream(mx.cpu):
        det_signs, det_logs = slogdet(to_f64(mos))
        slater, sign = signed_logsumexp(det_logs, det_signs)
        slater = to_f32(slater)
        sign = sign.astype(mx.float32)

    # jastrow (diagonal-masked before the sqrt; see wavefunction.py)
    alpha_par = softplus(mol_params["jastrow_alphas"][0])
    alpha_anti = softplus(mol_params["jastrow_alphas"][1])
    anti = (spins[:, None] != spins[None, :]).astype(mx.float32)
    tri = mx.array(np.triu(np.ones((e, e), dtype="float32"), 1))
    c = (-0.25 * alpha_par * (1 - anti) - 0.5 * alpha_anti * anti) * tri
    inv_alpha = (1 - anti) / alpha_par + anti / alpha_anti
    dee = r[:, :, None, :] - r[:, None, :, :]
    d2 = (dee * dee).sum(-1) + mx.eye(e)
    r_ee = mx.sqrt(d2 + 1e-26)
    jastrow = (mx.exp(-r_ee * inv_alpha) * c).sum(axis=(-1, -2))

    return mx.stop_gradient(sign), slater + jastrow
