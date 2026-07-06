"""Electron Transformer forward pass (x-dependent path of Orbformer).

Faithful port of oneqmc.wf.orbformer.electrons.ElectronTransformer with
oneqmc's LAC hyperparameters (4 layers, 8 heads, 32 feats/head,
16 featurization heads, edge features on). All electrons/nuclei active
(no masking) — v0 restriction.

Parameters are the flat {haiku_path/param: mx.array} dict from
mlxqmc.io.load_weights.
"""
import math

import mlx.core as mx

from .geom import norm, pairwise_self_distance_full
from .layers import layer_norm, linear, log_sigmoid

PREFIX = "orbformer_se/elec_transformer"

NUM_LAYERS = 4
NUM_HEADS = 8
KQ_DIM = 32
NUM_FEATS = 256  # 8 heads * 32
NUM_FEATURIZATION_HEADS = 16


def featurize_real_space_vector(xyz, *, sigmoid_shifts, projected_xyz, exp_scales):
    """Port of oneqmc featurize_real_space_vector — feature order matters."""
    r = norm(xyz, keepdims=True)  # eps=1e-26 inside sqrt
    sigmoids = [mx.sigmoid(shift - r) / shift for shift in sigmoid_shifts]
    exps = [scale * mx.exp(-scale * r) for scale in exp_scales]
    xyz_sigmoids = [xyz * s for s in sigmoids]
    xyz_exps = [xyz * e for e in exps]
    features = exps + sigmoids + xyz_exps + xyz_sigmoids
    features += [projected_xyz * s for s in sigmoids]
    features += [projected_xyz * e for e in exps]
    return mx.concatenate(features, axis=-1)


def featurize_diffs(params, xyz, nuc_feats):
    # MultiDimLinear((6, 3), no bias): w (nuc_feat_dim, 18) -> (N, 6, 3)
    proj = linear(params, f"{PREFIX}/~featurize_diffs/multi_dim_linear/linear", nuc_feats)
    proj_matrix = proj.reshape(*proj.shape[:-1], 6, 3)
    # xyz (E, N, 3) x proj_matrix (N, 6, 3) -> (E, N, 6)
    proj_xyz = (proj_matrix[None] @ xyz[..., None]).squeeze(-1) / math.sqrt(3)
    return featurize_real_space_vector(
        xyz, sigmoid_shifts=[2, 4], projected_xyz=proj_xyz, exp_scales=[1, 3]
    )


def build_feature_matrix(params, en_diffs_xyz, nuc_feats, spins):
    """en_diffs_xyz: (E, N, 3); nuc_feats: (N, 64); spins: (E,) of +/-1."""
    p = f"{PREFIX}/~build_feature_matrix"
    en_edge_feats = featurize_diffs(params, en_diffs_xyz, nuc_feats)  # (E, N, 40)
    en_edge_feats = linear(params, f"{p}/en_edge_fc", en_edge_feats)  # (E, N, 256)

    spin_idx = ((spins + 1) / 2).astype(mx.int32)  # 0 = down, 1 = up
    receiver_spins = params[f"{p}/spin_repr/embeddings"][spin_idx] / math.sqrt(2)  # (E, 256)
    sender_nuc_feats = linear(params, f"{p}/sender_nuc_fc", nuc_feats) / math.sqrt(2)  # (N, 256)

    gate = mx.sigmoid(receiver_spins[:, None, :] + sender_nuc_feats[None, :, :])
    return en_edge_feats * gate  # (E, N, 256)


def attention_block(params, block_path, feats, ee_dists):
    """MaskedMultiHeadSelfAttention + PsiformerDense, all-active mask."""
    p = f"{block_path}/masked_mh_self_attention"
    e = feats.shape[0]

    x = layer_norm(feats, eps=1e-2)  # param_free_ln
    queries = linear(params, f"{p}/queries/linear", x).reshape(e, NUM_HEADS, KQ_DIM)
    queries = queries / math.sqrt(KQ_DIM)
    keys = linear(params, f"{p}/keys/linear", x).reshape(e, NUM_HEADS, KQ_DIM)
    values = linear(params, f"{p}/values/linear", x).reshape(e, NUM_HEADS, KQ_DIM)
    receiver_gate = linear(params, f"{p}/receiver_gate/linear", x).reshape(e, NUM_HEADS, KQ_DIM)

    # Distance-based attention bias: (E, E, 1) -> per-head (E, E, H)
    edges_as_feats = ee_dists[..., None]
    edge_scaled = edges_as_feats @ params[f"{p}/edge_scale/w"]  # (E, E, H)
    edges_bias = -mx.abs(edge_scaled) + log_sigmoid(8.0 - edges_as_feats)

    # logits: (Q, K, H)
    logits = mx.einsum("qhc,khc->qkh", queries, keys) + edges_bias
    attn = mx.softmax(logits, axis=-2)  # over K
    out = mx.einsum("qkh,khf->qhf", attn, values)

    out = out * mx.sigmoid(receiver_gate)
    out = out.reshape(e, NUM_FEATS)
    out = linear(params, f"{p}/linear", out)  # final_linear_layer (no bias)
    feats = feats + out

    # FFN: param_free_ln -> Linear -> tanh, residual
    h = layer_norm(feats, eps=1e-2)
    h = mx.tanh(linear(params, f"{block_path}/transformer_dense/decoder", h))
    return feats + h


def electron_transformer(params, r, nuc_coords, nuc_feats, spins):
    """r: (E, 3) electron positions; returns (E, 256) features."""
    en_diffs = r[:, None, :] - nuc_coords[None, :, :]  # (E, N, 3)
    en_feats = build_feature_matrix(params, en_diffs, nuc_feats, spins)

    # Reduction over nuclei with featurization heads
    e = r.shape[0]
    en_feats = en_feats.reshape(e, en_feats.shape[1], NUM_FEATURIZATION_HEADS, -1)
    e_feats_headed = en_feats.sum(axis=-3)  # (E, 16, 16)
    e_feats_headed = layer_norm(e_feats_headed, eps=1.0)  # no_upscale_ln
    e_feats = e_feats_headed.reshape(e, -1)  # (E, 256)

    feats = linear(params, f"{PREFIX}/e_encoder", layer_norm(e_feats, eps=1e-2))

    ee_dists = pairwise_self_distance_full(r, eps=1e-10)  # (E, E)
    for i in range(NUM_LAYERS):
        block = f"{PREFIX}/transformer_block" + ("" if i == 0 else f"_{i}")
        feats = attention_block(params, block, feats, ee_dists)
    return feats
