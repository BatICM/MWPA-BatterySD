"""Cell inputs for Eqs. (1)-(8). A common time-varying offset cancels."""

import numpy as np


def from_millivolts(values):
    """Build [200, cells, 3] from resampled voltage or centered voltage in mV."""
    v = np.asarray(values, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != 200 or v.shape[1] < 2 or not np.isfinite(v).all():
        raise ValueError("Expected 200 finite voltage rows and at least two cells")
    delta = v - np.median(v, axis=1, keepdims=True)
    centered = delta - np.median(delta, axis=1, keepdims=True)
    mad = np.maximum(0.5, np.median(np.abs(centered), axis=1, keepdims=True))
    z = np.clip(centered / (1.4826 * mad + 1e-6), -20, 20)
    order = np.argsort(v, axis=1, kind="stable")
    rank = np.empty_like(v)
    rank[np.arange(len(v))[:, None], order] = np.arange(v.shape[1]) / (v.shape[1] - 1)
    return np.stack((delta, z, rank), axis=-1)


def from_volts(volts):
    """Use original synchronized [time, cells] measurements if available."""
    v = np.asarray(volts, dtype=np.float64)
    if v.ndim != 2 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Supply a finite voltage matrix with at least two samples")
    grid = np.linspace(0, 1, 200)
    times = np.linspace(0, 1, len(v))
    interpolated = np.column_stack([np.interp(grid, times, col) for col in v.T])
    return from_millivolts(1000 * interpolated)


def qas_features(x, scale_volts):
    """Undo the QAS residual scale recorded before NPZ serialization."""
    if not np.isfinite(scale_volts) or scale_volts <= 0:
        raise ValueError("Invalid QAS scale in residual_abs_p95")
    return from_millivolts(x[..., 0] * (1000.0 * scale_volts))
