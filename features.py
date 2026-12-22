"""Original cache layout, segment scoring and per-domain normalization."""
import numpy as np
CELL_IN_CHANNELS = 3

def standardize_x(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"single sample X should be [T,N,C], got {x.shape}")
    if x.shape[0] != 200 and x.shape[1] == 200:
        x = np.transpose(x, (1, 0, 2))
    if x.shape[-1] != CELL_IN_CHANNELS:
        raise ValueError(f"input channels should be {CELL_IN_CHANNELS}, got {x.shape}")
    return x


def qas_z(scores):
    x = np.asarray(scores, dtype=np.float32)
    if len(x) == 0:
        return x
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return ((x - med) / (1.4826 * mad + 1e-6)).astype(np.float32)


def ess_z(scores):
    x = np.asarray(scores, dtype=np.float32)
    if len(x) == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return ((x - med) / (1.4826 * mad + 1e-6)).astype(np.float32)
