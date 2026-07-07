"""VMC energy-gradient utilities.

Clipping matches oneqmc's MedianAbsDeviationClipAndMask: clip to
median +/- width * mean(|E - median|)  (mean absolute deviation from the
median — NOT the median absolute deviation, despite oneqmc's class name;
logged in PORTING_NOTES.md). Default width 5.0 (LAC config clip_width).

The surrogate loss for parameter gradients is
    L = 2 * mean((E_clip - mean(E_clip)) . log_psi)
whose gradient is the standard VMC estimator g = 2 E[(E_L - E) grad log psi].
"""
import mlx.core as mx
import numpy as np


def clip_local_energies(e_loc: mx.array, width: float = 5.0) -> mx.array:
    e_np = np.asarray(e_loc, dtype=np.float64)
    median = np.median(e_np)
    dev = width * np.abs(e_np - median).mean()
    return mx.array(np.clip(e_np, median - dev, median + dev).astype(np.float32))


def vmc_gradient_weights(e_loc: mx.array, width: float = 5.0) -> mx.array:
    """Per-sample weights w_i = 2 (E_clip,i - mean(E_clip)) / N (detached)."""
    e_clip = clip_local_energies(e_loc, width)
    w = 2.0 * (e_clip - e_clip.mean()) / e_clip.shape[0]
    return mx.stop_gradient(w)
