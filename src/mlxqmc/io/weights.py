import json
import os

import mlx.core as mx
import numpy as np


def load_weights(weights_dir: str) -> dict[str, mx.array]:
    """Load converted LAC weights as a flat {haiku_path/param: mx.array} dict.

    Parameter names follow the JAX checkpoint's haiku paths verbatim
    (see weights/name_map.json, an identity map by construction).
    """
    npz = np.load(os.path.join(weights_dir, "weights.npz"))
    with open(os.path.join(weights_dir, "name_map.json")) as f:
        name_map = json.load(f)
    params = {}
    for src_name, dst_name in name_map.items():
        params[dst_name] = mx.array(npz[src_name])
    return params
