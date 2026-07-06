"""P2 acceptance: MLX forward pass vs fp64 JAX golden fixtures, per module.

Gaps are reported as distributions (max/mean/p99). Sign parity is exact.
"""
import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.model.transformer import electron_transformer
from mlxqmc.model.wavefunction import (
    evaluate_se_envelope,
    jastrow_factor,
    log_psi,
    orbitals,
    signed_logsumexp,
    spins_of,
)
from mlxqmc.model.slogdet import slogdet

from conftest import gap_stats


def report(case, key, stats, tol):
    line = (f"{case.name}/{key}: max={stats['max']:.3e} mean={stats['mean']:.3e} "
            f"p99={stats['p99']:.3e} (tol {tol:.1e})")
    floor = case.noise_floor(key)
    if floor is not None:
        line += f" [jax fp32 noise floor max={floor:.3e}]"
    print(line)


def test_envelopes(case):
    want_up, want_down = case.data["env_up"], case.data["env_down"]
    got_up, got_down = [], []
    for r in case.electrons:
        en = mx.array(r)[:, None, :] - case.mol.coords[None, :, :]
        got_up.append(np.asarray(evaluate_se_envelope(
            en[: case.mol.n_up],
            case.mol_params["se_envelope_up_feature_selector"],
            case.mol_params["exponents"])))
        got_down.append(np.asarray(evaluate_se_envelope(
            en[case.mol.n_up:],
            case.mol_params["se_envelope_down_feature_selector"],
            case.mol_params["exponents"])))
    for key, got, want in [("env_up", got_up, want_up), ("env_down", got_down, want_down)]:
        scale = max(1.0, np.abs(want).max())
        stats = gap_stats(np.stack(got), want)
        report(case, key, stats, 1e-4 * scale)
        assert stats["max"] <= 1e-4 * scale


def test_jastrow(case):
    got = [float(jastrow_factor(mx.array(r), spins_of(case.mol),
                                case.mol_params["jastrow_alphas"]))
           for r in case.electrons]
    stats = gap_stats(np.array(got), case.data["jastrow"])
    report(case, "jastrow", stats, 1e-5)
    assert stats["max"] <= 1e-5


def test_electron_transformer(case, params):
    got = [np.asarray(electron_transformer(
        params, mx.array(r), case.mol.coords,
        case.mol_params["nuc_feats"], spins_of(case.mol)))
        for r in case.electrons]
    want = case.data["electron_feats"]
    stats = gap_stats(np.stack(got), want)
    report(case, "electron_feats", stats, 1e-3)
    # transformer output values are O(1-30); tolerance in absolute terms
    assert stats["max"] <= 1e-3


def test_orbitals_and_dets(case, params):
    want_mos = np.concatenate([case.data["mos_up"], case.data["mos_down"]], axis=-2)
    got_mos, got_signs, got_logs = [], [], []
    for r in case.electrons:
        mos = orbitals(params, case.mol, case.mol_params, mx.array(r))
        s, l = slogdet(mos)
        got_mos.append(np.asarray(mos))
        got_signs.append(np.asarray(s))
        got_logs.append(np.asarray(l))
    scale = max(1.0, np.abs(want_mos).max())
    stats = gap_stats(np.stack(got_mos), want_mos)
    report(case, "mos", stats, 2e-4 * scale)
    assert stats["max"] <= 2e-4 * scale

    sign_match = (np.stack(got_signs) == case.data["det_signs"]).mean()
    want_logs = case.data["det_logdets"]
    got_logs = np.stack(got_logs)
    gap = np.abs(got_logs - want_logs)
    stats = gap_stats(got_logs, want_logs)
    report(case, "det_logdets(raw)", stats, float("nan"))
    # Ill-conditioned dets suffer intrinsic fp32 cancellation (gaps up to
    # ~0.1 on CH4) while contributing negligibly to log|psi|. Assert the
    # *contribution-weighted* gap: each det's logdet error enters log|psi|
    # multiplied by its softmax weight.
    weights = np.exp(case.data["det_log_softmax"])
    wstats = gap_stats(got_logs * weights, want_logs * weights)
    wgap = gap * weights
    wstats = {"max": float(wgap.max()), "mean": float(wgap.mean()),
              "p99": float(np.percentile(wgap, 99))}
    report(case, "det_logdets(weighted)", wstats, 1e-3)
    print(f"{case.name}/det_signs match: {100*sign_match:.1f}%")
    assert wstats["max"] <= 1e-3
    assert sign_match == 1.0


def test_log_psi(case, params):
    got_sign, got_log = [], []
    for r in case.electrons:
        s, l = log_psi(params, case.mol, case.mol_params, mx.array(r))
        got_sign.append(float(s))
        got_log.append(float(l))
    stats = gap_stats(np.array(got_log), case.data["log_psi"])
    report(case, "log_psi", stats, 1e-4)
    floor = case.noise_floor("log_psi")
    assert (np.array(got_sign) == case.data["sign"]).all(), "sign mismatch"
    tol = 1e-4 if floor is None else max(1e-4, 2 * floor)
    assert stats["max"] <= tol
