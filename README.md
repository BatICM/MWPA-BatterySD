# Margin-weighted prototype adaptation for battery fault detection

This repository provides the joint MWPA transfer code and CH model weights. The processed QAS and ESS charging segments are available in the [data release](https://github.com/BatICM/MWPA-BatterySD/releases/tag/data-v1). The two entry points share the same loss function in [model.py](model.py).

## Quick start

Use Python 3.12 and PyTorch 2.5.1. Install a PyTorch build compatible with your hardware. Clone the repository or download the source code. The source code ZIP does not include the datasets.

Download the archives for the experiment you want to run. Save them directly to `inputs/` alongside `ch.pt` and `SHA256SUMS.txt`.

| Experiment | Required files |
| --- | --- |
| QAS | [qas.zip](https://github.com/BatICM/MWPA-BatterySD/releases/download/data-v1/qas.zip) |
| ESS | [ess-01.zip](https://github.com/BatICM/MWPA-BatterySD/releases/download/data-v1/ess-01.zip) and [ess-02.zip](https://github.com/BatICM/MWPA-BatterySD/releases/download/data-v1/ess-02.zip) |

Keep the original filenames. From the repository root, install the dependencies and run the command for the dataset you downloaded.

~~~bash
python -m pip install -r requirements.txt
python transfer_qas.py --k 1 --repeats 1 --deterministic
python transfer_ess.py --k 1 --repeats 1 --deterministic
~~~

On first use, transfer.py checks each required ZIP against [SHA256SUMS.txt](inputs/SHA256SUMS.txt) and extracts the dataset into inputs/qas or inputs/ess. Leave at least 7 GB free in addition to the downloaded files and experiment outputs. Existing expanded datasets are reused.

Run all support sizes and repetitions with the commands below. Completed splits in the same output directory are reused.

~~~bash
python transfer_qas.py --deterministic
python transfer_ess.py --deterministic
~~~

## Included inputs

| Path | Contents |
| --- | --- |
| inputs/ch.pt | CH state dictionary with 58 tensors. Optimizer state and training configuration have been removed. |
| inputs/qas.zip | 7,336 normal segments across 333 vehicles and 133 self-discharge segments across 5 vehicles. Includes metadata, 29 normal shards and the fault array with cell labels. |
| inputs/ess-01.zip | ESS metadata and the first 3,839 segments, including labels and masks |
| inputs/ess-02.zip | The remaining 3,840 ESS segments, including labels and masks |

QAS uses 220 cells. ESS uses 416 cells and contains 5,547 normal segments and 2,132 fault segments. Both domains store 200 time steps and three precomputed channels per segment. ESS excludes 84 segments with fewer than 200 original time steps during training and evaluation. Segment sampling and the original caps still apply.

Device identifiers and ESS filenames have been replaced by consistent codes. Absolute source paths and original file lists were removed. The cached measurements and labels were retained. Two ESS physical identifiers occur in both states, yielding 13 normal and 29 faulty cluster groups across 40 physical identifiers. The original splitting procedure is preserved. Verify isolation if your study requires strictly disjoint physical units across states.

## Code

| File | Purpose |
| --- | --- |
| transfer_qas.py | Adaptation and vehicle-level evaluation for QAS |
| transfer_ess.py | Adaptation and cluster-level evaluation for ESS |
| transfer.py | Configuration, seed control and CH checkpoint loading |
| model.py | Shared neural network blocks and joint margin weighting |
| features.py | Cached input layout and score normalization |
| requirements.txt | Tested dependency versions |

## Custom input locations

Use --data to specify an existing expanded qas or ess directory and --checkpoint for an alternative compatible CH checkpoint. The default layout after extraction is shown below.

~~~text
inputs/
  ch.pt
  qas/
    normal/
      metadata_qas_normal_fullcharge_T200_C3.csv
      qas_normal_fullcharge_T200_C3_shards/shard_*.npz
    fault/
      metadata_qas_self_discharge_fullcharge_T200_C3.csv
      qas_self_discharge_fullcharge_T200_C3.npz
  ess/
    ess_qc_v1_filtered_metadata.csv
    ess_fullcharge_T200_C3_all_inconsistency_shards/
      X_cell/
      y_cell/
      y_cell_mask/
~~~

The checkpoint must contain compatible model weights, either as a state dictionary or under model_state. Both readers use precomputed three-channel segments in time-by-cell-by-channel order with 200 time steps. Keep the preprocessing used by the CH checkpoint and the original cell order.

- QAS expects NPZ arrays named X in segment order, with one metadata row per segment. Metadata must align with the concatenated shards. Use a stable device key in vin_norm. Each faulty sample must have one annotated positive. Supply cell_y or y_cell in the archive, or a 1-based fault_cell_number in the metadata. Annotations come from the input data.
- ESS uses vin_norm, is_fault, raw_len, fault_cells and relative paths x_path, y_cell_path and y_cell_mask_path in the metadata. Provide aligned NPY arrays for each input, label vector and mask. Use 1-based indices in fault_cells. Check device identity across states and verify split isolation before interpreting results.

QAS uses k = 1, 2 with batches of 16 and up to 20 epochs. ESS uses k = 1, 3, 5 with batches of 1 and up to 8 epochs. Each support size defaults to ten repetitions. The scripts keep the original segment caps and early stopping. The deterministic option requests deterministic kernels on the same software and hardware stack.

## Joint objective

For each valid labeled normal cell in a normal sample and each annotated positive in a faulty sample, compute the source cosine similarity for the true class minus that for the other class. Convert this margin to a weight using twice the sigmoid of twice the margin, clipped to [0.25, 2]. The source prototypes and the weights are detached. Both cell classification BCE and source-prototype cross entropy use the same weights and average over the same selected cells. The original positive-class correction is retained inside BCE. Cell ranking keeps its hard negatives and receives no margin weights. The pack objective and normal-risk penalty also receive no margin weights.

## Outputs

The scripts write per-split metrics, predictions and summary CSVs under mwpa_runs or mwpa_deterministic_runs. Completed splits are resumed by name. Use a fresh --output directory after changing the data, checkpoint or training settings. Per-device files can contain identifiers and labels. Keep generated outputs private.

AUROC and average precision measure detection ranking. F1 uses a threshold calibrated on normal target units. End-to-end Top-5 requires detection and at least one annotated cell among the five highest-ranked cells.

This implementation applies margin weighting to both cell classification and prototype adaptation. The earlier prototype-only runs used a different objective. This bundle does not claim exact reproduction of historical manuscript figures.
