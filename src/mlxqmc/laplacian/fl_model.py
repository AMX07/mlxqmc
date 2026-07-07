"""Orbformer forward pass in forward-Laplacian (FL) space, batched.

Mirrors mlxqmc.model.{transformer,wavefunction} op for op, but every
x-dependent value is an fl.FL triple with a leading batch axis B on values
and (n, B, ...) jacobians (n = 3*n_elec; batch elements are independent).
Produces (sign, log|psi|, grad, lap) for a whole walker batch in a single
forward pass. Constants (weights, mol_params, spin embeddings) stay plain
mx.arrays. MLX 0.31.2 ignores custom_function .vmap rules, hence native
batching instead of mx.vmap (see PORTING_NOTES.md).
"""
import math

import mlx.core as mx
import numpy as np

from ..model.layers import softplus
from ..model.slogdet import to_f32, to_f64
from ..model.transformer import (
    KQ_DIM,
    NUM_FEATS,
    NUM_FEATURIZATION_HEADS,
    NUM_HEADS,
    NUM_LAYERS,
    PREFIX,
)
from ..model.wavefunction import N_DETERMINANTS, Molecule, spins_of
from . import fl


def _linear(params, path, a: fl.FL) -> fl.FL:
    return fl.linear_const(a, params[f"{path}/w"], params.get(f"{path}/b"))


def _abs(a: fl.FL) -> fl.FL:
    return fl.FL(mx.abs(a.x), mx.sign(a.x)[None] * a.j, mx.sign(a.x) * a.l)


def _dist_sq(diffs: fl.FL) -> fl.FL:
    return fl.fsum(fl.mul(diffs, diffs), axis=-1, keepdims=False)


def featurize(params, diffs: fl.FL, nuc_feats: mx.array) -> fl.FL:
    """featurize_diffs: (B, E, N, 3) FL -> (B, E, N, 40) FL."""
    proj = nuc_feats @ params[f"{PREFIX}/~featurize_diffs/multi_dim_linear/linear/w"]
    proj_matrix = proj.reshape(nuc_feats.shape[0], 6, 3)  # constant
    proj_xyz = fl.einsum_const("nqc,benc->benq", proj_matrix, diffs)
    proj_xyz = fl.mul(proj_xyz, 1.0 / math.sqrt(3))

    r = fl.sqrt_shifted(_dist_sq(diffs), 1e-26)  # (B, E, N)
    r1 = fl.reshape(r, *r.x.shape, 1)
    sigmoids = [fl.mul(fl.sigmoid(fl.sub(float(s), r1)), 1.0 / s) for s in (2, 4)]
    exps = [fl.mul(fl.exp(fl.mul(r1, -float(s))), float(s)) for s in (1, 3)]
    feats = exps + sigmoids
    feats += [fl.mul(diffs, e) for e in exps]
    feats += [fl.mul(diffs, s) for s in sigmoids]
    feats += [fl.mul(proj_xyz, s) for s in sigmoids]
    feats += [fl.mul(proj_xyz, e) for e in exps]
    return fl.concat(feats, axis=-1)


def electron_transformer_fl(params, r3: fl.FL, mol: Molecule, nuc_feats: mx.array):
    """r3: (B, E, 3) FL -> (B, E, 256) FL."""
    b, e = r3.x.shape[0], r3.x.shape[1]
    spins = spins_of(mol)
    p = f"{PREFIX}/~build_feature_matrix"

    diffs = fl.add(fl.reshape(r3, b, e, 1, 3), -mol.coords[None, None, :, :])
    edge = featurize(params, diffs, nuc_feats)
    edge = _linear(params, f"{p}/en_edge_fc", edge)  # (B, E, N, 256)

    # constant sender/receiver gate
    spin_idx = ((spins + 1) / 2).astype(mx.int32)
    recv = params[f"{p}/spin_repr/embeddings"][spin_idx] / math.sqrt(2)
    snd = (nuc_feats @ params[f"{p}/sender_nuc_fc/w"]
           + params[f"{p}/sender_nuc_fc/b"]) / math.sqrt(2)
    gate = mx.sigmoid(recv[:, None, :] + snd[None, :, :])  # (E, N, 256)
    en_feats = fl.mul(edge, gate)

    en_feats = fl.reshape(en_feats, b, e, -1, NUM_FEATURIZATION_HEADS,
                          NUM_FEATS // NUM_FEATURIZATION_HEADS)
    headed = fl.fsum(en_feats, axis=2)
    headed = fl.layer_norm(headed, eps=1.0)
    feats = fl.reshape(headed, b, e, NUM_FEATS)
    feats = _linear(params, f"{PREFIX}/e_encoder", fl.layer_norm(feats, eps=1e-2))

    # e-e distances for the attention bias (eps=1e-10; diagonal-safe: the
    # second-derivative factor stays ~1e14, well below fp32 max)
    dee = fl.sub(fl.reshape(r3, b, e, 1, 3), fl.reshape(r3, b, 1, e, 3))
    r_ee = fl.sqrt_shifted(_dist_sq(dee), 1e-10)  # (B, E, E)

    for i in range(NUM_LAYERS):
        block = f"{PREFIX}/transformer_block" + ("" if i == 0 else f"_{i}")
        pb = f"{block}/masked_mh_self_attention"
        x = fl.layer_norm(feats, eps=1e-2)
        q = fl.reshape(_linear(params, f"{pb}/queries/linear", x), b, e, NUM_HEADS, KQ_DIM)
        q = fl.mul(q, 1.0 / math.sqrt(KQ_DIM))
        k = fl.reshape(_linear(params, f"{pb}/keys/linear", x), b, e, NUM_HEADS, KQ_DIM)
        v = fl.reshape(_linear(params, f"{pb}/values/linear", x), b, e, NUM_HEADS, KQ_DIM)
        gate_r = fl.reshape(_linear(params, f"{pb}/receiver_gate/linear", x),
                            b, e, NUM_HEADS, KQ_DIM)

        edges1 = fl.reshape(r_ee, b, e, e, 1)
        scaled = fl.linear_const(edges1, params[f"{pb}/edge_scale/w"])  # (B,E,E,H)
        bias = fl.add(fl.neg(_abs(scaled)), fl.log_sigmoid(fl.sub(8.0, edges1)))

        logits = fl.add(fl.bilinear("bqhc,bkhc->bqkh", q, k), bias)
        attn = fl.softmax(logits, axis=-2)
        out = fl.bilinear("bqkh,bkhf->bqhf", attn, v)
        out = fl.mul(out, fl.sigmoid(gate_r))
        out = fl.reshape(out, b, e, NUM_FEATS)
        out = _linear(params, f"{pb}/linear", out)
        feats = fl.add(feats, out)

        h = fl.layer_norm(feats, eps=1e-2)
        h = fl.tanh(_linear(params, f"{block}/transformer_dense/decoder", h))
        feats = fl.add(feats, h)
    return feats


def log_psi_fl_batched(params, mol: Molecule, mol_params, r: mx.array):
    """r: (B, E, 3) -> (sign (B,), FL(log|psi|) with x (B,), j (n, B), l (B,))."""
    b, e = r.shape[0], mol.n_elec
    rin = fl.fl_input_batched(r.reshape(b, -1))
    r3 = fl.reshape(rin, b, e, 3)

    # envelopes
    diffs = fl.add(fl.reshape(r3, b, e, 1, 3), -mol.coords[None, None, :, :])
    r_en = fl.sqrt_shifted(_dist_sq(diffs), 1e-26)  # (B, E, N)
    zeta = mol_params["exponents"][0]  # (N, K) constant

    def envelope(r_slice: fl.FL, coef):
        expo = fl.exp(fl.mul(fl.reshape(r_slice, *r_slice.x.shape, 1), -zeta[None]))
        return fl.einsum_const("ojkd,bijk->bdio", coef, expo)

    env_up = envelope(fl.getitem(r_en, (slice(None), slice(0, mol.n_up))),
                      mol_params["se_envelope_up_feature_selector"])
    env_down = envelope(fl.getitem(r_en, (slice(None), slice(mol.n_up, e))),
                        mol_params["se_envelope_down_feature_selector"])

    feats = electron_transformer_fl(params, r3, mol, mol_params["nuc_feats"])

    def project(f: fl.FL, coef):
        proj = fl.linear_const(f, coef)
        proj = fl.reshape(proj, b, f.x.shape[1], e, N_DETERMINANTS)
        return fl.transpose(proj, (0, 3, 1, 2))  # (B, D, E_s, n_orb)

    mos_up = fl.mul(env_up, project(
        fl.getitem(feats, (slice(None), slice(0, mol.n_up))),
        mol_params["final_linear_up"]))
    mos_down = fl.mul(env_down, project(
        fl.getitem(feats, (slice(None), slice(mol.n_up, e))),
        mol_params["final_linear_down"]))
    mos = fl.concat([mos_up, mos_down], axis=-2)  # (B, D, E, E)

    # Determinant block in fp64 on the CPU stream (Metal has no fp64; the
    # linalg already runs on CPU). Near-singular determinants (cond ~1e6)
    # amplify fp32 det-block arithmetic into ~5e-3 relative gradient error;
    # in fp64 the end-to-end gradient error drops to <1e-4. The matrices are
    # tiny (n_det x E x E), so the cost is negligible. See PORTING_NOTES.md.
    with mx.stream(mx.cpu):
        mos64 = fl.FL(to_f64(mos.x), to_f64(mos.j), to_f64(mos.l))
        det_signs, logdets = fl.slogdet(mos64)
        slater64, sign = fl.signed_logsumexp(logdets, det_signs)
        slater = fl.FL(to_f32(slater64.x), to_f32(slater64.j), to_f32(slater64.l))
        sign = sign.astype(mx.float32)

    # jastrow: diagonal masked into the value before the sqrt — the
    # second-derivative factor of sqrt(d2+1e-26) at d2=0 is -0.25e39, which
    # Metal's subnormal flush turns into inf (then 0*inf=NaN). c=0 on the
    # diagonal so the value change is inert.
    spins = spins_of(mol)
    alpha_par = softplus(mol_params["jastrow_alphas"][0])
    alpha_anti = softplus(mol_params["jastrow_alphas"][1])
    anti = (spins[:, None] != spins[None, :]).astype(mx.float32)
    tri = mx.array(np.triu(np.ones((e, e), dtype="float32"), 1))
    c = (-0.25 * alpha_par * (1 - anti) - 0.5 * alpha_anti * anti) * tri
    inv_alpha = (1 - anti) / alpha_par + anti / alpha_anti

    dee = fl.sub(fl.reshape(r3, b, e, 1, 3), fl.reshape(r3, b, 1, e, 3))
    d2 = fl.add(_dist_sq(dee), mx.eye(e))
    r_ee = fl.sqrt_shifted(d2, 1e-26)
    jastrow = fl.fsum(fl.mul(fl.exp(fl.mul(r_ee, -inv_alpha)), c), axis=(-1, -2))

    return sign, fl.add(slater, jastrow)


def log_psi_fl(params, mol: Molecule, mol_params, r_flat: mx.array):
    """Single-config wrapper: r_flat (3E,) -> (sign scalar, FL(log|psi|))."""
    sign, out = log_psi_fl_batched(params, mol, mol_params,
                                   r_flat.reshape(1, mol.n_elec, 3))
    return sign[0], fl.FL(out.x[0], out.j[:, 0], out.l[0])
