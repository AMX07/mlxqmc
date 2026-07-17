"""Native MLX port of the x-independent Orbformer modules (Phase 6).

Computes mol_params (the 7-tensor per-geometry cache) directly from the
molecule specification, removing the JAX preprocessing dependency:

    Nuclei GNN        -> nuc_feats (N, 64)
    Orbital Generator -> orbital features (n_orb, N, 128)
    glue              -> envelope selectors, final_linear_{up,down},
                         exponents, jastrow_alphas

Forward-only: no derivatives w.r.t. electron positions ever flow through
these modules, so no Laplacian rules are needed. All-active (no masking),
neutral molecules, identity orbital permutation — the v0 restrictions.

Faithfulness notes (see PORTING_NOTES.md):
  - oneqmc's MaskedMessagePassingLayer contains
    `edge_part.at[diag].set(0.0)` WITHOUT assigning the result — dead code
    under JAX immutability, so self-edges are NOT zeroed. Replicated by
    doing nothing.
  - The Orbital Generator uses OrbLayerNorm: variance over the feature
    axis, max-pooled over the nuclei axis, eps=1.0.
  - The Nuclei GNN dense blocks have biases; the Orbital Generator ones
    do not. Both use tanh.
"""
import math

import mlx.core as mx
import numpy as np

from .layers import layer_norm, linear, softplus
from .wavefunction import Molecule

ROOT = "orbformer_se/~compute_params_from_orbital_transformer"
N_DETERMINANTS = 16
N_ENVELOPES = 8
FINAL_INNER = 256  # attn_dim * n_attn_heads
MAX_CHARGE = 9     # fixed by the LAC checkpoint (45 = 9*10/2 orbital slots)


def _featurize_edges(coords: mx.array) -> mx.array:
    """featurize_real_space_vector(nn_diffs, sigmoid_shifts=[2,4,6]) — 16 dims:
    [exp(-r), sig(2-r)/2, sig(4-r)/4, sig(6-r)/6, xyz*exp, xyz*sig2,
     xyz*sig4, xyz*sig6]."""
    xyz = coords[:, None, :] - coords[None, :, :]  # (N, N, 3)
    r = mx.sqrt((xyz * xyz).sum(-1, keepdims=True) + 1e-26)
    sigmoids = [mx.sigmoid(s - r) / s for s in (2.0, 4.0, 6.0)]
    exps = [mx.exp(-r)]
    feats = exps + sigmoids + [xyz * e for e in exps] + [xyz * s for s in sigmoids]
    return mx.concatenate(feats, axis=-1)  # (N, N, 16)


def _orb_layer_norm(x: mx.array, nuc_axis: int, eps: float = 1.0) -> mx.array:
    """OrbLayerNorm: normalize over the last axis with the variance
    max-pooled over the nuclei axis (prevents upweighting components living
    on multiple nuclei)."""
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    max_var = var.max(axis=nuc_axis, keepdims=True)
    return (x - mean) * mx.rsqrt(max_var + eps)


def _mpnn_layer(params, path, feats, edges, num_heads, msg_dim, ln,
                node_feats=None):
    """MaskedMessagePassingLayer, all-active. feats: (..., N, F);
    edges: (N, N, 16); ln: callable applied at entry and to per-head updates."""
    x = ln(feats)
    edge_part = linear(params, f"{path}/edge_message/linear", edges)
    edge_part = edge_part.reshape(*edge_part.shape[:-1], num_heads, msg_dim)
    # NOTE: oneqmc "zeroes" self-edges with an unassigned .at[].set() — a
    # no-op under JAX immutability. Self-edges stay live; replicate exactly.

    def heads(name, v):
        h = linear(params, f"{path}/{name}/linear", v)
        return h.reshape(*h.shape[:-1], num_heads, msg_dim)

    receiver = heads("receiver", x) / math.sqrt(2)
    sender = heads("sender", x) / math.sqrt(2)
    # (..., sender, receiver, heads, msg)
    rs = mx.tanh(receiver[..., None, :, :, :] + sender[..., :, None, :, :])
    if node_feats is not None:
        rn = heads("receiver_node", node_feats)
        sn = heads("sender_node", node_feats)
        rs = rs * mx.sigmoid((rn[..., None, :, :, :] + sn[..., :, None, :, :])
                             / math.sqrt(2))
    messages = rs * edge_part
    updates = messages.sum(axis=-4)  # sum over senders -> (..., N, heads, msg)
    updates = ln(updates)
    return updates.reshape(*updates.shape[:-2], -1)


def nuclei_gnn(params, mol: Molecule, species: mx.array) -> mx.array:
    """-> nuc_feats (N, 64). no_upscale_ln everywhere (eps=1.0); dense with
    bias and Identity pre-norm (PsiformerDense defaults)."""
    p = f"{ROOT}/nuclei_gnn"
    emb = params[f"{p}/initial_nuc_feats/embeddings"][species - 1]  # (N, 64)
    edges = _featurize_edges(mol.coords)
    ln = lambda x: layer_norm(x, eps=1.0)

    feats = emb
    for i in range(3):
        block = f"{p}/mpnn_block" + ("" if i == 0 else f"_{i}")
        feats = feats + _mpnn_layer(params, f"{block}/masked_mh_mpnn", feats,
                                    edges, num_heads=2, msg_dim=32, ln=ln)
        feats = feats + mx.tanh(
            linear(params, f"{block}/mpnn_dense/decoder", feats))
    return ln(feats)


def orbital_generator(params, mol: Molecule, nuc_feats: mx.array) -> mx.array:
    """-> orbital features (n_orb, N, 128), n_orb = n_elec (all-active)."""
    p = f"{ROOT}/orbital_generator"
    n = mol.coords.shape[0]
    charges = np.asarray(mol.charges).astype(int)

    # generate_spd_orbitals: for nucleus k with charge Z (cumulative offset
    # c), orbital rows c..c+Z-1 get one-hot slots Z(Z-1)/2 + i on nucleus k.
    # (Neutral molecules; identity permutation since all electrons active.)
    total_slots = MAX_CHARGE * (MAX_CHARGE + 1) // 2
    orb = np.zeros((mol.n_elec, n, total_slots), dtype=np.float32)
    cum = 0
    for k, z in enumerate(charges):
        preceding = z * (z - 1) // 2
        for i in range(z):
            orb[cum + i, k, preceding + i] = 1.0
        cum += z

    feats = mx.array(orb) @ params[f"{p}/orbital_embeddings/w"]  # (orb, N, 128)
    edges = _featurize_edges(mol.coords)
    ln = lambda x: _orb_layer_norm(x, nuc_axis=1)

    for i in range(3):
        block = f"{p}/mpnn_block" + ("" if i == 0 else f"_{i}")
        feats = feats + _mpnn_layer(params, f"{block}/masked_mh_mpnn", feats,
                                    edges, num_heads=4, msg_dim=32, ln=ln,
                                    node_feats=nuc_feats)
        # mpnn_dense: OrbLayerNorm -> Linear (no bias) -> tanh
        h = _orb_layer_norm(feats, nuc_axis=1)
        feats = feats + mx.tanh(
            linear(params, f"{block}/mpnn_dense/decoder", h))
    return feats


def compute_mol_params(params, mol: Molecule, species=None) -> dict:
    """Native mol_params: drop-in replacement for the JAX-generated cache."""
    if species is None:
        species = np.asarray(mol.charges).astype(np.int32)
    species = mx.array(np.asarray(species).astype(np.int32))

    nuc_feats = nuclei_gnn(params, mol, species)
    orb = orbital_generator(params, mol, nuc_feats)  # (n_orb, N, 128)

    up_orb = orb * mx.sigmoid(linear(params, f"{ROOT}/orb_gate_up", orb))
    down_orb = orb * mx.sigmoid(linear(params, f"{ROOT}/orb_gate_down", orb))

    # exponents: species embedding -> 0.1 + softplus, leading placeholder dim
    zeta = params["orbformer_se/~get_exponents/se_exponents/embeddings"][species - 1]
    exponents = (0.1 + softplus(zeta))[None]  # (1, N, 8)

    coef_scale = 1.0 / math.sqrt(N_ENVELOPES)
    env_root = "orbformer_se/~get_envelope_parameters_from_orbital_transformer"

    def envelope_coef(feats, mdl):
        out = linear(params, f"{env_root}/{mdl}/linear", feats)
        return coef_scale * out.reshape(*out.shape[:-1], N_ENVELOPES, N_DETERMINANTS)

    def final_linear(feats, creator):
        inputs = feats.sum(axis=-2)  # sum over nuclei -> (n_orb, 128)
        out = linear(params, f"{ROOT}/{creator}/linear", inputs)
        out = out.reshape(-1, FINAL_INNER, N_DETERMINANTS)  # (orb, 256, 16)
        return out.transpose(1, 0, 2).reshape(FINAL_INNER, -1)

    return {
        "exponents": exponents,
        "se_envelope_up_feature_selector": envelope_coef(up_orb, "multi_dim_linear"),
        "se_envelope_down_feature_selector": envelope_coef(down_orb, "multi_dim_linear_1"),
        "final_linear_up": final_linear(up_orb, "final_linear_creator"),
        "final_linear_down": final_linear(down_orb, "final_linear_creator_1"),
        "jastrow_alphas": params["orbformer_se/jastrow_alphas"],
        "nuc_feats": nuc_feats,
    }
