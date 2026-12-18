"""Cluster-level ESS transfer from CH."""

from pathlib import Path
from features import from_millivolts
import numpy as np
import pandas as pd


def segments(root, seed, auxiliary=None):
    df = pd.read_csv(root / "ess_qc_v1_filtered_metadata.csv", low_memory=False)
    df = df[df.raw_len >= 200].sample(frac=1, random_state=seed)
    df = df.groupby("cluster_uid").head(50)

    def read(name):
        path = Path(str(name).replace("\\", "/"))
        return np.load((auxiliary or root) / path, allow_pickle=False)

    for row in df.itertuples():
        x = from_millivolts(read(row.x_path)[..., 0])
        y = read(row.y_cell_path).reshape(-1).astype(bool)
        mask = read(row.y_cell_mask_path).reshape(-1).astype(bool)
        yield str(row.cluster_uid), str(row.vin_norm), int(row.is_fault), x, y, mask


if __name__ == "__main__":
    from transfer import run

    run("ess", segments)
