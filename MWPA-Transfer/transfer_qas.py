"""Vehicle-level QAS transfer from CH."""

import warnings
from pathlib import Path
from features import qas_features
import numpy as np
import pandas as pd


def segments(root, seed, auxiliary=None):
    normal = root if auxiliary else root / "normal"
    fault = auxiliary or root / "fault"
    # The two metadata tables index different NPZ layouts.
    df = pd.read_csv(normal / "metadata_qas_normal_fullcharge_T200_C3.csv")
    if "v_min" in df and (df.v_min <= 0).any():
        warnings.warn(
            "Nonpositive cell voltages in QAS metadata. Verify the original "
            "channel selection before interpreting performance.",
            RuntimeWarning,
        )
    df = df.sample(frac=1, random_state=seed).groupby("vin_norm").head(10)
    folder = normal / "qas_normal_fullcharge_T200_C3_shards"
    for shard, rows in df.groupby("shard_file"):
        with np.load(folder / Path(shard).name) as data:
            x = data["X"]
            indices = data.get("meta_indices")
            for row in rows.itertuples():
                if indices is not None and int(indices[row.local_index]) != row.global_index:
                    raise ValueError("QAS metadata and shard indices disagree")
                y = np.zeros(x.shape[2], dtype=bool)
                yield str(row.vin_norm), str(row.vin_norm), 0, qas_features(
                    x[row.local_index], row.residual_abs_p95
                ), y, ~y

    df = pd.read_csv(fault / "metadata_qas_self_discharge_fullcharge_T200_C3.csv")
    if "v_min" in df and (df.v_min <= 0).any():
        warnings.warn(
            "Nonpositive cell voltages in QAS metadata. Verify the original "
            "channel selection before interpreting performance.",
            RuntimeWarning,
        )
    df = df.sample(frac=1, random_state=seed).groupby("vin_norm").head(30)
    with np.load(fault / "qas_self_discharge_fullcharge_T200_C3.npz") as data:
        x, labels = data["X"], data["cell_y"]
        for row in df.itertuples():
            y = labels[row.global_index].astype(bool)
            yield str(row.vin_norm), str(row.vin_norm), 1, qas_features(
                x[row.global_index], row.residual_abs_p95
            ), y, np.ones_like(y)


if __name__ == "__main__":
    from transfer import run

    run("qas", segments)
