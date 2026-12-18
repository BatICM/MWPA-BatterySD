# MWPA for battery self-discharge detection

Two main few-shot transfer experiments start from a CH checkpoint. QAS evaluates vehicles and ESS evaluates storage clusters. Each run adapts a fresh copy of the same model.

## Run

Use Python 3.12. The commands below assume a compatible PyTorch installation and the local inputs described below. This code-only release includes neither the CH weights nor target measurements.

~~~bash
python -m pip install -r requirements.txt
python transfer_qas.py --checkpoint inputs/ch.pt --data inputs/qas
python transfer_ess.py --checkpoint inputs/ch.pt --data inputs/ess
~~~

The scripts use CUDA when available. Set `--device cpu` for CPU execution or `--output path/to/results` for a separate run directory. The default directory is `runs/`. Reusing a directory replaces that task's CSVs.

## Inputs

Use a trusted CH checkpoint trained with prototype contrast (coefficient 0.05). Supply the original `model_state` checkpoint or its tensor state dictionary. Loading checks all parameter names and shapes. The loader converts the original positive linear logit scale to its logarithm once.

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
    [relative NPY paths listed in the metadata]
~~~

- QAS requires 220 cells. Both tables contain vin_norm, global_index and residual_abs_p95 in volts. The normal table adds shard_file and local_index. NPZ files contain X, and the fault archive contains aligned binary cell_y labels. For separate folders, set --data to the normal folder and --fault-dir to the fault folder.
- ESS requires 416 cells. The table contains cluster_uid, vin_norm, is_fault, raw_len, x_path, y_cell_path and y_cell_mask_path. Each row references three NPY files with a segment, binary cell labels and a binary label mask. Use --array-root if relative array paths start outside the metadata directory.
- Both readers expect 200 time steps, fixed cell order, a consistent set of fault annotations per unit and no padded cells within a stored segment. Every faulty unit needs a valid positive annotation.

## Method

1. **Inputs, Eqs. (1)–(8).** features.py computes median voltage deviation in mV, clipped robust z-score and percentile rank. The MAD floor is 0.5 mV and z is clipped to ±20. Ties use cell order. For raw measurements, from_volts accepts a synchronized time-by-cell array in volts and linearly resamples it to 200 steps.
2. **Adaptation, Eqs. (18)–(28).** The temporal encoder and inter-cell Transformer remain frozen in evaluation mode. Only their features are cached. The projection, target prototypes, risk pooling and head, and logit scale are updated. Detached source-margin weights multiply both cell BCE and prototype cross entropy. Both losses average over the same selected cells across a batch, including labeled cells in normal samples and annotated positives in faulty samples. Ranking uses every valid positive-negative pair within eligible samples. Risk suppression averages over normal samples.
3. **Evaluation, Eqs. (29)–(34).** For each unit, retain the highest-scoring 20% of segments rounded up by mean top-K raw probability. Average the selected raw probabilities cell by cell. Combine their top-K mean with mean head risk in equal proportions. K uses q = 0.02 with the paper's bounds. Localization averages per-segment median/MAD standardized scores. Only normal calibration units set the 95th percentile threshold. No calibration or test scores select weights or epochs.

## Protocol and implementation choices

| Domain | Normal adaptation / calibration / test | Fault support k | Fault test | Epochs |
| --- | --- | --- | --- | --- |
| QAS | 200 / 67 / 66 fixed | 1, 2 | 5 − k | 20 |
| ESS | 3 / 5 / 5 reshuffled | 1, 3, 5 | 29 − k | 8 |

Each k uses ten repeats. Default seed 42 fixes the input subsample. Split seeds add 1000 × k and the zero-based repeat number. ESS groups state-specific cluster IDs by physical vin_norm so that one physical unit cannot cross partitions.

Implementation defaults for settings without a unique manuscript value include batch size 16, AdamW learning rate 0.0003, weight decay 0.0001, gradient norm limit 5, gamma 2, weight bounds [0.25, 2], temperature 0.15, ranking margin 0.5 and normal margin 0.1. Coefficients for pack, cell, ranking, normal suppression and prototype losses are 1, 1, 0.3, 0.2 and 0.05.

QAS samples up to ten segments per normal vehicle and 30 per support vehicle. The 300-segment normal adaptation budget covers every adaptation vehicle. Faulty query vehicles use up to eight segments. ESS retains raw lengths of at least 200 and uses up to 50 segments per adaptation cluster. Calibration and other test units use up to ten segments each.

## Outputs and interpretation

The two entry points write per-split metrics and means with sample standard deviations to {domain}_splits.csv and {domain}_summary.csv. AUPRC uses average precision. Top5 requires detection plus a top-five hit, averaged over faulty query units. Recall5_macro averages the fraction of annotated cells recovered per faulty unit without the detection gate.

These scripts implement the joint weighting method. They do not assert numerical reproduction of historical manuscript tables. The QAS adapter restores the first normalized residual channel using residual_abs_p95. Check the original voltage columns if metadata reports nonpositive voltages. The ESS adapter recenters the first cached mV channel and recomputes z-scores and ranks. Cached clipping, quantization and interpolation cannot be reversed. Prefer original voltages for an exact preprocessing audit.
