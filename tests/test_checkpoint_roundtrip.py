"""P1 acceptance: converted weights match the pickle source bit-for-bit."""
import os
import pickle

import mlx.core as mx
import numpy as np
import pytest

from mlxqmc.io import load_weights

CHKPT = "thirdparty/oneqmc/checkpoints/lac/lac.chkpt"
WEIGHTS_DIR = "weights"


@pytest.fixture(scope="module")
def source_params():
    if os.environ.get("ORBFORMER_PICKLE_LOADING") != "1":
        pytest.skip("set ORBFORMER_PICKLE_LOADING=1 to compare against the pickle")
    with open(CHKPT, "rb") as f:
        _, (_, params, _) = pickle.load(f)
    return {
        f"{mod}/{name}": np.asarray(arr)
        for mod, leaves in params.items()
        for name, arr in leaves.items()
    }


def test_roundtrip_bit_exact(source_params):
    mlx_params = load_weights(WEIGHTS_DIR)
    assert set(mlx_params) == set(source_params)
    n_total = 0
    for key, src in source_params.items():
        got = np.asarray(mlx_params[key])
        assert got.shape == src.shape, key
        assert got.dtype == np.float32, key
        assert np.array_equal(got, src.astype(np.float32)), f"mismatch in {key}"
        n_total += src.size
    assert len(mlx_params) == 88
    assert n_total == 3_032_938


def test_loader_returns_mx_arrays():
    params = load_weights(WEIGHTS_DIR)
    for k, v in params.items():
        assert isinstance(v, mx.array), k
        assert v.dtype == mx.float32, k
