"""Joint MWPA QAS main transfer experiment. Run with --help for local paths."""
import os
import re
import json
import math
import copy
import random
import itertools
from pathlib import Path
from collections import defaultdict, OrderedDict

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 1. Config
# =============================================================================

from transfer import load_ch, settings, source_models, EXPERIMENTS, set_seed, ensure_dir
from model import mwpa_losses, AttentionPooling1D, MaskedAttentionPool, CellTemporalEncoder, ProjectionHead
from features import standardize_x, qas_z as robust_z_per_segment

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0
QAS_PARTS = [
    {
        "name": "qas_normal",
        "label": 0,
        "npz": "qas_normal_fullcharge_T200_C3_shards",
        "npz_pattern": "shard_*.npz",
        "meta": None,
        "root_candidates": [],
    },
    {
        "name": "qas_self_discharge",
        "label": 1,
        "npz": "qas_self_discharge_fullcharge_T200_C3.npz",
        "npz_pattern": "*.npz",
        "meta": None,
        "root_candidates": [],
    },
]

RECURSIVE_QAS_CACHE_SEARCH = True
QAS_NPZ_LRU_MAX_SHARDS = 96
CELL_IN_CHANNELS = 3

# ----------------------------------------------------------------------------
# k-shot 设置
# ----------------------------------------------------------------------------
K_SHOTS = [1, 2]
N_REPEATS = 10
DEBUG_MAX_COMBINATIONS = None
RESUME_PARTIAL = True

# 正常车辆划分比例：adapt 用于目标域训练，calib 只用于阈值校准，test 只用于 FAR 测试。
NORMAL_ADAPT_RATIO = 0.60
NORMAL_CALIB_RATIO = 0.20
NORMAL_TEST_RATIO = 0.20

# 控制训练规模。
# 使用原始正式批次的片段抽样上限。
MAX_NORMAL_ADAPT_SEGMENTS_TOTAL = 300
MAX_FAULT_SUPPORT_SEGMENTS_PER_VEHICLE = 30
MAX_CALIB_SEGMENTS_PER_VEHICLE = 10        # cap per normal vehicle before applying total cap
MAX_TEST_SEGMENTS_PER_VEHICLE = 10           # cap per normal vehicle before applying total cap
MAX_CALIB_SEGMENTS_TOTAL = 50               # QAS normal calib total cap, ESS-like lightweight setting
MAX_NORMAL_TEST_SEGMENTS_TOTAL = 50         # QAS normal test total cap, ESS-like lightweight setting
MAX_FAULT_TEST_SEGMENTS_PER_VEHICLE = 8     # keep several segments for each held-out fault vehicle

# 训练参数
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 4
MIN_DELTA = 1e-4
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0

# 加速设置：不再每轮完整跑 calib 推理；只在指定 epoch 跑。
EVAL_EVERY_EPOCH = 4     # lightweight: 4；设为 1 表示每轮评估
TRAIN_PRINT_EVERY = 9999
INFER_PRINT_EVERY = 9999

# 目标域微调：冻结 cell_encoder + transformer，仅更新 proj_sd/prototypes/pack_head/logit_scale。
# 这样体现“异常子空间/原型少样本适配”，避免目标域小样本全模型过拟合。
TRAIN_PROJ_SD = True
TRAIN_PROTOTYPES = True
TRAIN_PACK_HEAD = True
TRAIN_LOGIT_SCALE = True
FREEZE_CELL_ENCODER = True
FREEZE_TRANSFORMER = True

# Loss weights
LAMBDA_PACK = 1.0
LAMBDA_CELL = 1.0
LAMBDA_RANK = 0.3
LAMBDA_NORMAL_SUPPRESS = 0.2
RANK_MARGIN = 0.5
RANK_TOP_NEG = 20
NORMAL_RISK_MARGIN = 0.10
PROTO_TEMPERATURE = 0.15
RELIABILITY_WEIGHT_GAMMA = 2.0
RELIABILITY_WEIGHT_MIN = 0.25
RELIABILITY_WEIGHT_MAX = 2.0
TARGET_CD_WEIGHTING_NAME = "source_margin_cell_and_prototype"
CELL_POS_WEIGHT_CAP = 100.0
PACK_POS_WEIGHT_CAP = 20.0

# 模型结构必须与 CH 源域训练代码一致
D_MODEL = 128
D_PROTO = 64
CNN_HIDDEN = 64
LSTM_HIDDEN = 64
LSTM_LAYERS = 1
TRANSFORMER_LAYERS = 1
TRANSFORMER_HEADS = 4
TRANSFORMER_DROPOUT = 0.1
PACK_POOL_TOPK_RATIO = 0.02
PACK_POOL_MIN_K = 3
PACK_POOL_MAX_K = 20

# Evaluation
THRESHOLD_QUANTILE = 0.95
VEHICLE_AGG_METHOD = "top20_segment"   # all_mean / top10_segment / top20_segment
USE_ROBUST_CELL_SCORE_FOR_LOCALIZATION = True
SAVE_TOP_N_CELLS = 30
SAVE_FINETUNED_MODELS = False
SAVE_DIAGNOSTICS = False


# =============================================================================
# 2. Utility
# =============================================================================


def first_existing_key(keys_or_raw, candidates):
    keys = keys_or_raw.files if hasattr(keys_or_raw, "files") else keys_or_raw
    keys = set(keys)
    for k in candidates:
        if k in keys:
            return k
    return None


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def normalize_vehicle_id(x):
    s = str(x).strip()
    if s.lower() in ["nan", "none", "null", ""]:
        return s
    # Keep the full vehicle key for the split.
    return s


def extract_numeric_vehicle_id(x):
    s = str(x)
    matches = re.findall(r"(?<!\d)(\d{3})(?!\d)", s)
    if matches:
        return matches[-1]
    return None


def infer_vehicle_from_sample_id(sample_id):
    return extract_numeric_vehicle_id(sample_id)


def infer_vehicle_column(meta):
    candidates = ["vin_norm", "vin", "vehicle_id", "vehicle", "car_id", "car", "pack_id", "cluster_id"]
    for c in candidates:
        if c in meta.columns:
            return c
    return None


def topk_count_from_n(n_cells):
    k = int(math.ceil(PACK_POOL_TOPK_RATIO * int(n_cells)))
    k = max(PACK_POOL_MIN_K, k)
    k = min(PACK_POOL_MAX_K, k)
    k = min(k, int(n_cells))
    return max(k, 1)


def segment_risk_from_cell_score(cell_scores, topk=None):
    s = np.asarray(cell_scores, dtype=np.float32)
    if len(s) == 0:
        return 0.0
    if topk is None:
        topk = topk_count_from_n(len(s))
    topk = max(1, min(int(topk), len(s)))
    return float(np.nanmean(np.sort(s)[-topk:]))


def select_segment_indices(cell_scores_stack, method):
    n = len(cell_scores_stack)
    if n == 0:
        return np.asarray([], dtype=int)
    if method == "all_mean":
        return np.arange(n)
    risks = np.asarray([segment_risk_from_cell_score(s, None) for s in cell_scores_stack], dtype=float)
    if method == "top10_segment":
        k = max(1, int(math.ceil(0.10 * n)))
        return np.argsort(-risks)[:k]
    if method == "top20_segment":
        k = max(1, int(math.ceil(0.20 * n)))
        return np.argsort(-risks)[:k]
    raise ValueError(f"unknown vehicle agg method: {method}")


# =============================================================================
# 3. QAS cache loading
# =============================================================================

class NPZArrayLRU:
    def __init__(self, max_items=4):
        self.max_items = max(1, int(max_items))
        self.cache = OrderedDict()

    def get(self, path):
        path = os.path.abspath(str(path))
        if path in self.cache:
            arrays = self.cache.pop(path)
            self.cache[path] = arrays
            return arrays
        raw = np.load(path, allow_pickle=False)
        arrays = {k: raw[k] for k in raw.files}
        raw.close()
        self.cache[path] = arrays
        while len(self.cache) > self.max_items:
            self.cache.popitem(last=False)
        return arrays


QAS_ARRAY_CACHE = NPZArrayLRU(QAS_NPZ_LRU_MAX_SHARDS)


def _score_cache_file(path, part_name):
    name = path.name.lower()
    score = 0
    aliases = {
        "qas_normal": ["normal", "正常"],
        "qas_self_discharge": ["self", "discharge", "自放电"],
    }.get(part_name, [])
    score += sum(int(a.lower() in name) for a in aliases)
    score += int("fullcharge" in name) + int("t200" in name) + int("c3" in name)
    score -= int("result" in name) + int("metric" in name)
    try:
        size = path.stat().st_size / (1024 ** 2)
    except OSError:
        size = 0
    return (score, size)


def discover_metadata_csv(npz_paths, cfg, search_roots):
    if cfg.get("meta"):
        p = str(cfg["meta"])
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        return p

    search_dirs = []
    for p in npz_paths:
        parent = Path(p).parent
        search_dirs.append(parent)
        search_dirs.append(parent.parent)
    for r in search_roots:
        if r:
            search_dirs.append(Path(r))
    # unique preserving order
    seen = set(); dirs = []
    for d in search_dirs:
        try:
            key = str(d.resolve())
        except Exception:
            key = str(d)
        if key not in seen and d.exists():
            seen.add(key); dirs.append(d)

    candidates = []
    for d in dirs:
        iterator = d.rglob("*.csv") if RECURSIVE_QAS_CACHE_SEARCH else d.glob("*.csv")
        for item in iterator:
            candidates.append(item)
    if not candidates:
        print(f"[WARN] {cfg['name']} no metadata CSV found; use npz internal fields.")
        return None

    aliases = {
        "qas_normal": ["normal", "正常"],
        "qas_self_discharge": ["self", "discharge", "自放电"],
    }.get(cfg.get("name"), [])

    def score(path):
        name = path.stem.lower()
        meta_hit = int("metadata" in name) + int("meta" in name) + int("index" in name)
        alias_hit = sum(int(a.lower() in name) for a in aliases)
        bad = int("result" in name) + int("metric" in name) + int("prediction" in name)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return (meta_hit + alias_hit - bad, size)

    candidates = sorted(candidates, key=score, reverse=True)
    chosen = str(candidates[0])
    print(f"[CACHE META AUTO-DISCOVERY] {cfg['name']} -> {chosen}")
    return chosen


def resolve_cache_sources(cfg):
    exact = cfg.get("npz")
    pattern = cfg.get("npz_pattern", "*.npz")
    roots = [str(x) for x in cfg.get("root_candidates", []) if x]
    npz_paths = []
    search_roots = list(roots)

    if exact:
        exact_path = Path(str(exact))
        if exact_path.is_file():
            npz_paths = [str(exact_path.resolve())]
            search_roots.insert(0, str(exact_path.parent))
        elif exact_path.is_dir():
            npz_paths = [str(p.resolve()) for p in sorted(exact_path.glob(pattern))]
            search_roots.insert(0, str(exact_path))
        else:
            parent = exact_path.parent
            if parent.is_dir():
                npz_paths = [str(p.resolve()) for p in sorted(parent.glob(exact_path.name))]
            if not npz_paths:
                raise FileNotFoundError(f"{cfg['name']} npz path not found: {exact_path}")
    else:
        candidates = []
        for root in roots:
            rp = Path(root)
            if not rp.is_dir():
                continue
            iterator = rp.rglob("*.npz") if RECURSIVE_QAS_CACHE_SEARCH else rp.glob("*.npz")
            candidates.extend(list(iterator))
        if not candidates:
            raise FileNotFoundError(f"{cfg['name']} no npz found in roots={roots}")
        aggregate = [p for p in candidates if not p.name.lower().startswith("shard_")]
        if aggregate:
            aggregate = sorted(aggregate, key=lambda p: _score_cache_file(p, cfg["name"]), reverse=True)
            npz_paths = [str(aggregate[0].resolve())]
        else:
            shard_candidates = [p for p in candidates if p.name.lower().startswith("shard_")]
            groups = defaultdict(list)
            for p in shard_candidates:
                groups[str(p.parent.resolve())].append(p)
            selected = max(groups.values(), key=lambda xs: (len(xs), sum(x.stat().st_size for x in xs)))
            npz_paths = [str(p.resolve()) for p in sorted(selected)]

    if not npz_paths:
        raise FileNotFoundError(f"{cfg['name']} resolved zero npz files")
    print(f"[CACHE SOURCES] {cfg['name']} -> {len(npz_paths)} NPZ")
    for p in npz_paths[:8]:
        print(f"  {p} ({os.path.getsize(p)/(1024**2):.2f} MB)")
    if len(npz_paths) > 8:
        print(f"  ... remaining {len(npz_paths)-8} shards omitted")
    meta_path = discover_metadata_csv(npz_paths, cfg, search_roots)
    return npz_paths, meta_path


def inspect_npz_part(npz_path):
    with np.load(npz_path, allow_pickle=False) as raw:
        keys = list(raw.files)
        x_key = first_existing_key(raw, ["X_cell", "X", "samples", "data", "x"])
        if x_key is None:
            raise KeyError(f"{npz_path} no X array found")
        n_key = first_existing_key(raw, ["sample_id", "sample_ids", "vin_norm", "vin", "n_cells", "y_pack", "labels", "label"])
        n_samples = len(raw[n_key]) if n_key is not None else len(raw[x_key])
        small = {}
        for key in [
            "sample_id", "sample_ids", "id", "vin_norm", "vin", "vehicle_id", "vehicle",
            "n_cells", "num_cells", "cell_count", "y_pack", "label", "labels",
        ]:
            if key in raw.files:
                try:
                    small[key] = raw[key]
                except Exception:
                    pass
    return keys, int(n_samples), small


def prepare_part_meta(small_arrays, n_samples, part_name, fixed_label, meta_override=None):
    if meta_override is not None:
        meta = meta_override.copy().reset_index(drop=True)
    else:
        meta = pd.DataFrame({"sample_index": np.arange(n_samples)})
    if len(meta) != n_samples:
        if "sample_index" in meta.columns:
            meta = meta.sort_values("sample_index").reset_index(drop=True)
        if len(meta) != n_samples:
            raise ValueError(f"{part_name}: meta rows {len(meta)} != npz samples {n_samples}")
    if "sample_index" not in meta.columns:
        meta["sample_index"] = np.arange(len(meta))

    vehicle_col = infer_vehicle_column(meta)
    if vehicle_col is not None:
        meta["vin_norm"] = meta[vehicle_col].map(normalize_vehicle_id)
    else:
        sample_key = first_existing_key(small_arrays, ["vin_norm", "vin", "vehicle_id", "vehicle"])
        if sample_key is not None:
            meta["vin_norm"] = [normalize_vehicle_id(v) for v in small_arrays[sample_key]]
        elif "sample_id" in meta.columns:
            inferred = meta["sample_id"].map(infer_vehicle_from_sample_id)
            if inferred.isna().any():
                raise KeyError(f"{part_name}: cannot infer vehicle from sample_id")
            meta["vin_norm"] = inferred.map(normalize_vehicle_id)
        else:
            sid_key = first_existing_key(small_arrays, ["sample_id", "sample_ids", "id"])
            if sid_key is None:
                raise KeyError(f"{part_name}: no vehicle column or sample_id")
            sids = [str(v) for v in small_arrays[sid_key]]
            inferred = pd.Series(sids).map(infer_vehicle_from_sample_id)
            if inferred.isna().any():
                raise KeyError(f"{part_name}: cannot infer all vehicles from NPZ sample ids")
            meta["vin_norm"] = inferred.map(normalize_vehicle_id)

    if "sample_id" not in meta.columns:
        sid_key = first_existing_key(small_arrays, ["sample_id", "sample_ids", "id"])
        if sid_key is not None:
            meta["sample_id"] = [str(v) for v in small_arrays[sid_key]]
        else:
            meta["sample_id"] = [f"{part_name}_{i}" for i in range(n_samples)]
    meta["label"] = int(fixed_label)
    meta["part_name"] = part_name
    return meta.reset_index(drop=True)


class CachePart:
    def __init__(self, name, meta, fixed_label, npz_path, array_keys):
        self.name = name
        self.meta = meta.reset_index(drop=True)
        self.fixed_label = int(fixed_label)
        self.npz_path = npz_path
        keys = set(array_keys)
        self.x_key = first_existing_key(keys, ["X_cell", "X", "samples", "data", "x"])
        self.y_pack_key = first_existing_key(keys, ["y_pack", "label", "labels", "y"])
        self.y_cell_key = first_existing_key(keys, ["y_cell", "cell_y", "cell_label", "cell_labels"])
        self.y_cell_mask_key = first_existing_key(keys, ["y_cell_mask", "cell_mask", "valid_mask"])
        self.n_cells_key = first_existing_key(keys, ["n_cells", "num_cells", "cell_count"])
        if self.x_key is None:
            raise KeyError(f"{name}: no X key found")

    def _get_arrays(self):
        return QAS_ARRAY_CACHE.get(self.npz_path)

    def get_sample(self, i):
        arrays = self._get_arrays()
        row = self.meta.iloc[int(i)]
        x = standardize_x(arrays[self.x_key][int(i)])
        if self.n_cells_key is not None:
            n_cells = int(np.asarray(arrays[self.n_cells_key][int(i)]).reshape(-1)[0])
            n_cells = min(n_cells, x.shape[1])
        elif "n_cells" in row.index and pd.notna(row["n_cells"]):
            n_cells = min(int(row["n_cells"]), x.shape[1])
        else:
            n_cells = x.shape[1]
        x = x[:, :n_cells, :]
        label = int(self.fixed_label)
        vin = normalize_vehicle_id(row["vin_norm"])

        if self.y_cell_key is not None:
            y_cell = np.asarray(arrays[self.y_cell_key][int(i)], dtype=np.int64).reshape(-1)[:n_cells]
            y_cell = (y_cell > 0).astype(np.int64)
        else:
            y_cell = np.zeros(n_cells, dtype=np.int64)
        if label == 0:
            y_cell[:] = 0
        elif self.y_cell_key is None:
            # The NPZ one-hot labels are preferred; metadata uses 1-based indices.
            if "fault_cell_number" not in row or pd.isna(row["fault_cell_number"]):
                raise ValueError("Faulty QAS samples need cell_y or fault_cell_number")
            cell = int(row["fault_cell_number"])
            if not 1 <= cell <= n_cells:
                raise ValueError("Invalid 1-based QAS fault-cell index")
            y_cell[cell - 1] = 1

        if self.y_cell_mask_key is not None:
            y_mask = np.asarray(arrays[self.y_cell_mask_key][int(i)]).astype(bool).reshape(-1)[:n_cells]
        else:
            y_mask = np.ones(n_cells, dtype=bool)
        if label > 0:
            y_mask[y_cell > 0] = True
        if label > 0 and int(y_cell.sum()) != 1:
            raise RuntimeError(f"QAS fault sample has invalid y_cell: vin={vin}, positive={int(y_cell.sum())}")

        return {
            "X_cell": x.astype(np.float32),
            "y_pack": label,
            "y_cell": y_cell.astype(np.int64),
            "y_cell_mask": y_mask.astype(bool),
            "vin_norm": vin,
            "sample_id": str(row.get("sample_id", f"{self.name}_{i}")),
            "sample_index": int(row.get("sample_index", i)),
            "domain": self.name,
            "n_cells": int(n_cells),
        }


class CacheBundle:
    def __init__(self, parts, meta):
        self.parts = parts
        self.meta = meta.reset_index(drop=True)

    def get_sample_by_global_index(self, global_index):
        row = self.meta.iloc[int(global_index)]
        part = self.parts[int(row["part_id"])]
        return part.get_sample(int(row["local_index"]))


def load_qas_bundle(qas_parts_cfg):
    parts = []
    meta_rows = []
    next_part_id = 0
    for cfg in qas_parts_cfg:
        npz_paths, meta_path = resolve_cache_sources(cfg)
        inspected = []
        total = 0
        for p in npz_paths:
            keys, n, small = inspect_npz_part(p)
            inspected.append((p, keys, n, small))
            total += n
        global_meta = None
        if meta_path is not None:
            cand = pd.read_csv(meta_path)
            if len(cand) == total:
                global_meta = cand.reset_index(drop=True)
                print(f"[META] {cfg['name']} use global metadata rows={len(global_meta)}")
            elif len(npz_paths) == 1 and len(cand) == inspected[0][2]:
                global_meta = cand.reset_index(drop=True)
            else:
                print(f"[WARN] {cfg['name']} meta rows={len(cand)} != npz total={total}, ignore metadata.")

        offset = 0
        for shard_idx, (npz_path, keys, n_samples, small_arrays) in enumerate(inspected):
            meta_slice = None
            if global_meta is not None:
                meta_slice = global_meta.iloc[offset:offset+n_samples].copy().reset_index(drop=True)
            offset += n_samples
            shard_name = cfg["name"] if len(npz_paths) == 1 else f"{cfg['name']}_shard_{shard_idx:04d}"
            meta = prepare_part_meta(small_arrays, n_samples, shard_name, cfg["label"], meta_slice)
            part = CachePart(
                name=shard_name,
                meta=meta,
                fixed_label=cfg["label"],
                npz_path=npz_path,
                array_keys=keys,
            )
            parts.append(part)
            temp = meta.copy()
            temp["part_id"] = next_part_id
            temp["local_index"] = np.arange(len(temp))
            temp["npz_path"] = npz_path
            meta_rows.append(temp)
            next_part_id += 1
    all_meta = pd.concat(meta_rows, ignore_index=True)
    all_meta["global_index"] = np.arange(len(all_meta))
    print("\n[QAS SUMMARY]")
    print(all_meta.groupby("label").agg(n_vehicles=("vin_norm", "nunique"), n_samples=("global_index", "count")).to_string())
    return CacheBundle(parts, all_meta)


def audit_qas_fault_labels(qas_bundle, out_dir):
    fault_meta = qas_bundle.meta[qas_bundle.meta["label"] == 1].copy()
    rows = []
    for _, row in fault_meta.iterrows():
        sample = qas_bundle.get_sample_by_global_index(int(row["global_index"]))
        y = np.asarray(sample["y_cell"], dtype=int)
        pos = (np.where(y > 0)[0] + 1).tolist()
        rows.append({
            "global_index": int(row["global_index"]),
            "vin_norm": sample["vin_norm"],
            "sample_id": sample["sample_id"],
            "n_cells": len(y),
            "positive_count": len(pos),
            "positive_cells_1based": ",".join(map(str, pos)),
        })
    df = pd.DataFrame(rows)
    path = Path(out_dir) / "qas_selfdischarge_fault_label_audit.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    summary = df.groupby("vin_norm", as_index=False).agg(
        n_samples=("global_index", "count"),
        min_positive_count=("positive_count", "min"),
        max_positive_count=("positive_count", "max"),
        fault_cells=("positive_cells_1based", lambda x: ",".join(sorted(set(map(str, x))))),
    )
    print("\n[QAS SELF-DISCHARGE FAULT LABEL AUDIT]")
    print(summary.to_string(index=False))
    print("audit saved:", path)
    if (df["positive_count"] != 1).any():
        raise RuntimeError("QAS self-discharge y_cell labels invalid: positive_count != 1")
    return df, summary


# =============================================================================
# 4. Dataset / collate
# =============================================================================

class QASDataset(Dataset):
    def __init__(self, bundle, meta):
        self.bundle = bundle
        self.meta = meta.reset_index(drop=True)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[int(idx)]
        sample = self.bundle.get_sample_by_global_index(int(row["global_index"]))
        return sample


def collate_variable_cells(batch):
    B = len(batch)
    T = batch[0]["X_cell"].shape[0]
    C = batch[0]["X_cell"].shape[2]
    Nmax = max(item["X_cell"].shape[1] for item in batch)
    X_pad = np.zeros((B, T, Nmax, C), dtype=np.float32)
    valid_mask = np.zeros((B, Nmax), dtype=bool)
    y_pack = np.zeros(B, dtype=np.int64)
    y_cell = np.full((B, Nmax), -100, dtype=np.int64)
    y_cell_mask = np.zeros((B, Nmax), dtype=bool)
    vins, sample_ids, sample_indices, n_cells = [], [], [], []
    for b, item in enumerate(batch):
        X = item["X_cell"]
        N = X.shape[1]
        X_pad[b, :, :N, :] = X
        valid_mask[b, :N] = True
        y_pack[b] = int(item["y_pack"])
        y_cell[b, :N] = item["y_cell"]
        y_cell_mask[b, :N] = item["y_cell_mask"]
        vins.append(str(item["vin_norm"]))
        sample_ids.append(str(item["sample_id"]))
        sample_indices.append(int(item["sample_index"]))
        n_cells.append(int(N))
    return {
        "X_cell": torch.tensor(X_pad, dtype=torch.float32),
        "valid_mask": torch.tensor(valid_mask, dtype=torch.bool),
        "y_pack": torch.tensor(y_pack, dtype=torch.long),
        "y_cell": torch.tensor(y_cell, dtype=torch.long),
        "y_cell_mask": torch.tensor(y_cell_mask, dtype=torch.bool),
        "vin_norm": vins,
        "sample_id": sample_ids,
        "sample_index": sample_indices,
        "n_cells": n_cells,
    }


# =============================================================================
# 5. Model (same as CH source)
# =============================================================================

class SelfDischargePrototypeModel(nn.Module):
    def __init__(self, cell_in_channels=3, d_model=128, d_proto=64):
        super().__init__()
        self.d_model = d_model
        self.d_proto = d_proto
        self.cell_encoder = CellTemporalEncoder(cell_in_channels, CNN_HIDDEN, LSTM_HIDDEN, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=TRANSFORMER_HEADS,
            dim_feedforward=d_model * 4,
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.cell_transformer = nn.TransformerEncoder(encoder_layer, num_layers=TRANSFORMER_LAYERS)
        self.proj_sd = ProjectionHead(d_model, d_proto)
        self.prototypes = nn.Parameter(torch.randn(2, d_proto) * 0.02)
        nn.init.xavier_uniform_(self.prototypes)
        self.logit_scale = nn.Parameter(torch.tensor(5.0))
        self.pack_pool = MaskedAttentionPool(d_proto)
        self.pack_head = nn.Sequential(
            nn.Linear(d_proto + 5, d_proto),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_proto, 1),
        )

    def normalized_prototypes(self):
        return F.normalize(self.prototypes, dim=-1)

    def forward(self, X_cell, valid_mask):
        B, T, N, C = X_cell.shape
        x = X_cell.permute(0, 2, 1, 3).contiguous().view(B * N, T, C)

        # Speed-up for target adaptation:
        # When cell_encoder and Transformer are frozen, do not build their computation graph.
        if FREEZE_CELL_ENCODER and FREEZE_TRANSFORMER:
            with torch.no_grad():
                h = self.cell_encoder(x)
                H = h.view(B, N, self.d_model)
                H_rel = self.cell_transformer(H, src_key_padding_mask=~valid_mask)
            H_rel = H_rel.detach()
        elif FREEZE_CELL_ENCODER and (not FREEZE_TRANSFORMER):
            with torch.no_grad():
                h = self.cell_encoder(x)
            H = h.view(B, N, self.d_model).detach()
            H_rel = self.cell_transformer(H, src_key_padding_mask=~valid_mask)
        else:
            h = self.cell_encoder(x)
            H = h.view(B, N, self.d_model)
            H_rel = self.cell_transformer(H, src_key_padding_mask=~valid_mask)

        H_sd = self.proj_sd(H_rel)
        H_sd_norm = F.normalize(H_sd, dim=-1)
        P = self.normalized_prototypes()
        sims = torch.einsum("bnd,kd->bnk", H_sd_norm, P)
        sim_normal = sims[:, :, 0]
        sim_sd = sims[:, :, 1]
        cell_logits = self.logit_scale.clamp(1.0, 50.0) * (sim_sd - sim_normal)
        cell_probs = torch.sigmoid(cell_logits).masked_fill(~valid_mask, 0.0)

        valid_f = valid_mask.float()
        n_valid = torch.clamp(valid_f.sum(dim=1), min=1.0)
        mean_risk = (cell_probs * valid_f).sum(dim=1) / n_valid
        centered = (cell_probs - mean_risk[:, None]) * valid_f
        std_risk = torch.sqrt(torch.clamp((centered ** 2).sum(dim=1) / n_valid, min=1e-12))
        masked_probs = cell_probs.masked_fill(~valid_mask, -1e9)
        top1 = masked_probs.max(dim=1).values
        k = max(PACK_POOL_MIN_K, int(math.ceil(PACK_POOL_TOPK_RATIO * N)))
        k = min(PACK_POOL_MAX_K, max(1, k), N)
        topk_mean = torch.topk(masked_probs, k=k, dim=1).values.mean(dim=1)
        if torch.are_deterministic_algorithms_enabled():
            # Same lower median. Use stable ordering for ties in the optional mode.
            ordered = torch.sort(cell_probs.masked_fill(~valid_mask, 0.0), dim=1, stable=True).values
            approx_median = ordered[:, (ordered.shape[1] - 1) // 2]
        else:
            approx_median = torch.median(cell_probs.masked_fill(~valid_mask, 0.0), dim=1).values
        gap = top1 - approx_median
        pooled, cell_attn = self.pack_pool(H_sd_norm, valid_mask)
        stats = torch.stack([mean_risk, std_risk, top1, topk_mean, gap], dim=1)
        pack_logit = self.pack_head(torch.cat([pooled, stats], dim=1)).squeeze(-1)
        pack_prob = torch.sigmoid(pack_logit)
        return {
            "H_sd": H_sd,
            "H_sd_norm": H_sd_norm,
            "prototypes": P,
            "proto_sims": sims,
            "cell_logits": cell_logits,
            "cell_probs": cell_probs,
            "pack_logit": pack_logit,
            "pack_prob": pack_prob,
            "cell_attn": cell_attn,
            "risk_stats": stats,
        }


# =============================================================================
# 6. Model loading / freezing
# =============================================================================

def load_source_model(source_cfg):
    model = SelfDischargePrototypeModel(cell_in_channels=CELL_IN_CHANNELS, d_model=D_MODEL, d_proto=D_PROTO).to(DEVICE)
    ckpt_path = source_cfg["checkpoint"]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Source checkpoint not found: {ckpt_path}")
    state = load_ch(ckpt_path, DEVICE)
    missing, unexpected = model.load_state_dict(state, strict=True)
    print("\n[LOAD SOURCE MODEL]")
    print("ckpt:", ckpt_path)
    print("missing keys:", len(missing), "unexpected keys:", len(unexpected))
    source_protos = model.normalized_prototypes().detach().clone()
    return model, source_protos


def set_finetune_params(model):
    for p in model.parameters():
        p.requires_grad = False
    if not FREEZE_CELL_ENCODER:
        for p in model.cell_encoder.parameters():
            p.requires_grad = True
    if not FREEZE_TRANSFORMER:
        for p in model.cell_transformer.parameters():
            p.requires_grad = True
    if TRAIN_PROJ_SD:
        for p in model.proj_sd.parameters():
            p.requires_grad = True
    if TRAIN_PROTOTYPES:
        model.prototypes.requires_grad = True
    if TRAIN_PACK_HEAD:
        for p in model.pack_head.parameters():
            p.requires_grad = True
        for p in model.pack_pool.parameters():
            p.requires_grad = True
    if TRAIN_LOGIT_SCALE:
        model.logit_scale.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[FINETUNE PARAMS] trainable={n_train}/{n_all} ({100*n_train/max(n_all,1):.2f}%)")


def set_train_eval_modes(model):
    model.train()
    if FREEZE_CELL_ENCODER:
        model.cell_encoder.eval()
    if FREEZE_TRANSFORMER:
        model.cell_transformer.eval()


# =============================================================================
# 7. Losses
# =============================================================================

def cell_rank_loss(cell_logits, y_cell, valid_mask, y_cell_mask, margin=0.5, top_neg=20):
    losses = []
    B, N = cell_logits.shape
    for b in range(B):
        mask = valid_mask[b] & y_cell_mask[b] & (y_cell[b] >= 0)
        pos_mask = mask & (y_cell[b] > 0)
        neg_mask = mask & (y_cell[b] == 0)
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue
        pos_scores = cell_logits[b][pos_mask]
        neg_scores = cell_logits[b][neg_mask]
        k = min(top_neg, len(neg_scores))
        hard_neg = torch.topk(neg_scores, k=k).values
        diff = pos_scores.view(-1, 1) - hard_neg.view(1, -1)
        losses.append(F.relu(margin - diff).mean())
    if not losses:
        return torch.tensor(0.0, device=cell_logits.device)
    return torch.stack(losses).mean()


def total_loss_fn(outputs, batch, source_prototypes, cell_pos_weight, pack_pos_weight, lambda_cd_proto):
    y_pack = batch["y_pack"].float()
    valid_mask = batch["valid_mask"]
    y_cell = batch["y_cell"]
    y_cell_mask = batch["y_cell_mask"]
    loss_pack = F.binary_cross_entropy_with_logits(outputs["pack_logit"], y_pack, pos_weight=pack_pos_weight)
    loss_cell, loss_cd, cd_info = mwpa_losses(
        outputs, batch, source_prototypes, pos_weight=cell_pos_weight,
        temperature=PROTO_TEMPERATURE, gamma=RELIABILITY_WEIGHT_GAMMA,
        weight_min=RELIABILITY_WEIGHT_MIN, weight_max=RELIABILITY_WEIGHT_MAX,
    )
    loss_rank = cell_rank_loss(outputs["cell_logits"], y_cell, valid_mask, y_cell_mask, RANK_MARGIN, RANK_TOP_NEG)
    normal_mask = y_pack <= 0.5
    if normal_mask.any():
        normal_risk = outputs["pack_prob"][normal_mask]
        loss_norm = F.relu(normal_risk - NORMAL_RISK_MARGIN).mean()
    else:
        loss_norm = torch.tensor(0.0, device=y_pack.device)
    loss = (
        LAMBDA_PACK * loss_pack
        + LAMBDA_CELL * loss_cell
        + LAMBDA_RANK * loss_rank
        + LAMBDA_NORMAL_SUPPRESS * loss_norm
        + lambda_cd_proto * loss_cd
    )
    parts = {
        "loss": float(loss.detach().cpu()),
        "pack": float(loss_pack.detach().cpu()),
        "cell": float(loss_cell.detach().cpu()),
        "rank": float(loss_rank.detach().cpu()),
        "norm": float(loss_norm.detach().cpu()),
        "cd_proto": float(loss_cd.detach().cpu()),
        **cd_info,
    }
    return loss, parts


def compute_pos_weights_from_meta(meta):
    # 近似：QAS故障每个片段1个故障电芯；正常所有电芯负。
    cell_pos = 0
    cell_neg = 0
    for _, row in meta.iterrows():
        n = int(row.get("n_cells", 124)) if pd.notna(row.get("n_cells", 124)) else 124
        if int(row["label"]) == 1:
            cell_pos += 1
            cell_neg += max(n - 1, 1)
        else:
            cell_neg += n
    cell_pos = max(cell_pos, 1)
    cell_neg = max(cell_neg, 1)
    pack_pos = max(int((meta["label"].astype(int) == 1).sum()), 1)
    pack_neg = max(int((meta["label"].astype(int) == 0).sum()), 1)
    cell_w = min(cell_neg / cell_pos, CELL_POS_WEIGHT_CAP)
    pack_w = min(pack_neg / pack_pos, PACK_POS_WEIGHT_CAP)
    info = {
        "cell_pos": int(cell_pos),
        "cell_neg": int(cell_neg),
        "pack_pos": int(pack_pos),
        "pack_neg": int(pack_neg),
        "cell_pos_weight": float(cell_w),
        "pack_pos_weight": float(pack_w),
    }
    return torch.tensor([cell_w], dtype=torch.float32, device=DEVICE), torch.tensor([pack_w], dtype=torch.float32, device=DEVICE), info


# =============================================================================
# 8. Split construction
# =============================================================================

def sample_segments_by_vehicle(meta, max_per_vehicle=None, max_total=None, seed=42):
    rng = np.random.default_rng(seed)
    meta = meta.copy()
    rows = []
    if max_per_vehicle is not None:
        for _, g in meta.groupby("vin_norm"):
            if len(g) > max_per_vehicle:
                idx = rng.choice(g.index.values, size=max_per_vehicle, replace=False)
                rows.append(g.loc[idx])
            else:
                rows.append(g)
        meta = pd.concat(rows, axis=0) if rows else meta.iloc[[]]
    if max_total is not None and len(meta) > max_total:
        idx = rng.choice(meta.index.values, size=max_total, replace=False)
        meta = meta.loc[idx]
    return meta.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_normal_vehicles(normal_meta, seed=42):
    rng = np.random.default_rng(seed)
    vehicles = np.asarray(sorted(normal_meta["vin_norm"].astype(str).unique().tolist()))
    rng.shuffle(vehicles)
    n = len(vehicles)
    n_adapt = max(1, int(round(n * NORMAL_ADAPT_RATIO)))
    n_calib = max(1, int(round(n * NORMAL_CALIB_RATIO)))
    if n_adapt + n_calib >= n:
        n_adapt = max(1, n - 2)
        n_calib = 1
    adapt_v = vehicles[:n_adapt].tolist()
    calib_v = vehicles[n_adapt:n_adapt+n_calib].tolist()
    test_v = vehicles[n_adapt+n_calib:].tolist()
    if len(test_v) == 0:
        test_v = calib_v[-1:]
        calib_v = calib_v[:-1]
    return adapt_v, calib_v, test_v


def build_kshot_combinations(qas_meta, k_shot, seed=42):
    fault_v = sorted(qas_meta.loc[qas_meta["label"] == 1, "vin_norm"].astype(str).unique().tolist())
    combos = []
    if len(fault_v) <= int(k_shot):
        raise ValueError(f"k_shot={k_shot} must be smaller than the number of fault vehicles ({len(fault_v)}).")
    for repeat_id in range(int(N_REPEATS)):
        repeat_seed = int(seed) + 1000 * int(k_shot) + int(repeat_id)
        rng = np.random.default_rng(repeat_seed)
        train = sorted(rng.choice(fault_v, size=int(k_shot), replace=False).tolist())
        test = [v for v in fault_v if v not in set(train)]
        combos.append({
            "k_shot": int(k_shot),
            "repeat_id": int(repeat_id),
            "split_seed": int(repeat_seed),
            "combo_id": f"k{k_shot}_r{repeat_id:02d}_" + "_".join([str(extract_numeric_vehicle_id(v) or v) for v in train]),
            "fault_support_vehicles": train,
            "fault_test_vehicles": test,
        })
    # 固定顺序，保证四种方法共用完全一致的 repeat split。
    combos = sorted(combos, key=lambda x: x["combo_id"])
    if DEBUG_MAX_COMBINATIONS is not None:
        combos = combos[:int(DEBUG_MAX_COMBINATIONS)]
    return combos


def make_run_split(qas_meta, normal_adapt_v, normal_calib_v, normal_test_v, combo, seed=42):
    normal_adapt = qas_meta[(qas_meta["label"] == 0) & (qas_meta["vin_norm"].astype(str).isin(normal_adapt_v))].copy()
    normal_calib = qas_meta[(qas_meta["label"] == 0) & (qas_meta["vin_norm"].astype(str).isin(normal_calib_v))].copy()
    normal_test = qas_meta[(qas_meta["label"] == 0) & (qas_meta["vin_norm"].astype(str).isin(normal_test_v))].copy()
    fault_support = qas_meta[(qas_meta["label"] == 1) & (qas_meta["vin_norm"].astype(str).isin(combo["fault_support_vehicles"]))].copy()
    fault_test = qas_meta[(qas_meta["label"] == 1) & (qas_meta["vin_norm"].astype(str).isin(combo["fault_test_vehicles"]))].copy()

    normal_adapt = sample_segments_by_vehicle(normal_adapt, max_total=MAX_NORMAL_ADAPT_SEGMENTS_TOTAL, seed=seed)
    normal_calib = sample_segments_by_vehicle(
        normal_calib,
        max_per_vehicle=MAX_CALIB_SEGMENTS_PER_VEHICLE,
        max_total=MAX_CALIB_SEGMENTS_TOTAL,
        seed=seed,
    )
    normal_test = sample_segments_by_vehicle(
        normal_test,
        max_per_vehicle=MAX_TEST_SEGMENTS_PER_VEHICLE,
        max_total=MAX_NORMAL_TEST_SEGMENTS_TOTAL,
        seed=seed,
    )
    fault_support = sample_segments_by_vehicle(fault_support, max_per_vehicle=MAX_FAULT_SUPPORT_SEGMENTS_PER_VEHICLE, seed=seed)
    fault_test = sample_segments_by_vehicle(fault_test, max_per_vehicle=MAX_FAULT_TEST_SEGMENTS_PER_VEHICLE, seed=seed)

    train_meta = pd.concat([normal_adapt, fault_support], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    calib_meta = normal_calib.reset_index(drop=True)
    test_meta = pd.concat([normal_test, fault_test], ignore_index=True).reset_index(drop=True)
    return train_meta, calib_meta, test_meta, {
        "normal_adapt_vehicles": sorted(normal_adapt_v),
        "normal_calib_vehicles": sorted(normal_calib_v),
        "normal_test_vehicles": sorted(normal_test_v),
        "fault_support_vehicles": sorted(combo["fault_support_vehicles"]),
        "fault_test_vehicles": sorted(combo["fault_test_vehicles"]),
        "n_train_segments": len(train_meta),
        "n_calib_segments": len(calib_meta),
        "n_test_segments": len(test_meta),
    }


# =============================================================================
# 9. Train / inference / metrics
# =============================================================================

def move_batch_to_device(batch):
    out = dict(batch)
    for k in ["X_cell", "valid_mask", "y_pack", "y_cell", "y_cell_mask"]:
        out[k] = out[k].to(DEVICE)
    return out


def train_one_epoch(model, loader, optimizer, source_prototypes, cell_pos_weight, pack_pos_weight, lambda_cd_proto, tag=""):
    set_train_eval_modes(model)
    sums = defaultdict(float)
    total_n = 0
    for step, batch0 in enumerate(loader, start=1):
        batch = move_batch_to_device(batch0)
        outputs = model(batch["X_cell"], batch["valid_mask"])
        loss, parts = total_loss_fn(outputs, batch, source_prototypes, cell_pos_weight, pack_pos_weight, lambda_cd_proto)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
        optimizer.step()
        B = batch["X_cell"].shape[0]
        total_n += B
        for k, v in parts.items():
            sums[k] += float(v) * B
        if step == 1 or step % TRAIN_PRINT_EVERY == 0 or step == len(loader):
            print(
                f"    batch {step}/{len(loader)} | loss={parts['loss']:.4f} | pack={parts['pack']:.4f} | "
                f"cell={parts['cell']:.4f} | rank={parts['rank']:.4f} | cd={parts['cd_proto']:.4f} | norm={parts['norm']:.4f}",
                flush=True,
            )
    return {k: v / max(total_n, 1) for k, v in sums.items()}


@torch.no_grad()
def collect_records(model, loader, tag=""):
    model.eval()
    records = []
    for step, batch0 in enumerate(loader, start=1):
        batch = move_batch_to_device(batch0)
        outputs = model(batch["X_cell"], batch["valid_mask"])
        pack_prob = outputs["pack_prob"].detach().cpu().numpy()
        cell_probs = outputs["cell_probs"].detach().cpu().numpy()
        y_pack_np = batch["y_pack"].detach().cpu().numpy()
        y_cell_np = batch["y_cell"].detach().cpu().numpy()
        valid_np = batch["valid_mask"].detach().cpu().numpy()
        for i in range(batch["X_cell"].shape[0]):
            n = int(valid_np[i].sum())
            raw = cell_probs[i, :n].astype(np.float32)
            used = robust_z_per_segment(raw) if USE_ROBUST_CELL_SCORE_FOR_LOCALIZATION else raw
            records.append({
                "vin_norm": batch0["vin_norm"][i],
                "sample_id": batch0["sample_id"][i],
                "sample_index": batch0["sample_index"][i],
                "is_fault": int(y_pack_np[i]),
                "pack_score": float(pack_prob[i]),
                "cell_score_raw": raw,
                "cell_score_used": used,
                "y_cell": y_cell_np[i, :n].astype(np.int64),
                "n_cells": n,
            })
        if tag and (step == 1 or step % INFER_PRINT_EVERY == 0 or step == len(loader)):
            print(f"    inference {tag}: batch {step}/{len(loader)}", flush=True)
    return records


def prototype_diagnostics(model, source_prototypes, extra):
    target_p = model.normalized_prototypes().detach().cpu()
    source_p = F.normalize(source_prototypes.detach().cpu(), dim=-1)
    cos = torch.matmul(target_p, source_p.t()).numpy()
    target_pair_cos = float(torch.sum(target_p[0] * target_p[1]).item())
    source_pair_cos = float(torch.sum(source_p[0] * source_p[1]).item())
    row = dict(extra)
    row.update({
        "cos_target_normal_to_source_normal": float(cos[0, 0]),
        "cos_target_normal_to_source_sd": float(cos[0, 1]),
        "cos_target_sd_to_source_normal": float(cos[1, 0]),
        "cos_target_sd_to_source_sd": float(cos[1, 1]),
        "drift_normal_1_minus_cos": float(1.0 - cos[0, 0]),
        "drift_sd_1_minus_cos": float(1.0 - cos[1, 1]),
        "source_proto_pair_cos": source_pair_cos,
        "target_proto_pair_cos": target_pair_cos,
        "target_proto_separation_gain": float(source_pair_cos - target_pair_cos),
    })
    return row


@torch.no_grad()
def collect_margin_diagnostics(model, loader, source_prototypes, split_name, extra):
    model.eval()
    rows = []
    source_p = F.normalize(source_prototypes.to(DEVICE), dim=-1)
    target_p = model.normalized_prototypes().to(DEVICE)
    for batch0 in loader:
        batch = move_batch_to_device(batch0)
        outputs = model(batch["X_cell"], batch["valid_mask"])
        H = outputs["H_sd_norm"]
        src_sims = torch.einsum("bnd,kd->bnk", H, source_p)
        tgt_sims = torch.einsum("bnd,kd->bnk", H, target_p)
        src_margin = (src_sims[:, :, 1] - src_sims[:, :, 0]).detach().cpu().numpy()
        tgt_margin = (tgt_sims[:, :, 1] - tgt_sims[:, :, 0]).detach().cpu().numpy()
        valid_np = batch["valid_mask"].detach().cpu().numpy()
        y_pack_np = batch["y_pack"].detach().cpu().numpy()
        y_cell_np = batch["y_cell"].detach().cpu().numpy()
        y_cell_mask_np = batch["y_cell_mask"].detach().cpu().numpy()
        for i in range(batch["X_cell"].shape[0]):
            valid = valid_np[i].astype(bool) & y_cell_mask_np[i].astype(bool)
            pos = valid & (y_cell_np[i] > 0)
            neg = valid & (y_cell_np[i] <= 0)

            def mean_or_nan(a, m):
                return float(np.mean(a[m])) if np.any(m) else np.nan

            row = dict(extra)
            row.update({
                "split": split_name,
                "vin_norm": batch0["vin_norm"][i],
                "sample_id": batch0["sample_id"][i],
                "sample_index": batch0["sample_index"][i],
                "y_pack": int(y_pack_np[i]),
                "n_valid_cells": int(valid.sum()),
                "n_fault_cells": int(pos.sum()),
                "src_margin_all_mean": mean_or_nan(src_margin[i], valid),
                "src_margin_neg_mean": mean_or_nan(src_margin[i], neg),
                "src_margin_pos_mean": mean_or_nan(src_margin[i], pos),
                "tgt_margin_all_mean": mean_or_nan(tgt_margin[i], valid),
                "tgt_margin_neg_mean": mean_or_nan(tgt_margin[i], neg),
                "tgt_margin_pos_mean": mean_or_nan(tgt_margin[i], pos),
                "src_margin_gap_pos_minus_neg": mean_or_nan(src_margin[i], pos) - mean_or_nan(src_margin[i], neg),
                "tgt_margin_gap_pos_minus_neg": mean_or_nan(tgt_margin[i], pos) - mean_or_nan(tgt_margin[i], neg),
            })
            rows.append(row)
    return rows


def aggregate_records_to_vehicles(records, method=VEHICLE_AGG_METHOD):
    groups = defaultdict(list)
    for r in records:
        groups[str(r["vin_norm"])].append(r)
    rows = []
    for vin, items in groups.items():
        items = sorted(items, key=lambda x: str(x["sample_id"]))
        is_fault = int(items[0]["is_fault"])
        cell_stack = np.stack([it["cell_score_used"] for it in items], axis=0)
        raw_stack = np.stack([it["cell_score_raw"] for it in items], axis=0)
        idx = select_segment_indices(cell_stack, method)
        if len(idx) == 0:
            idx = np.arange(len(items))
        vehicle_cell_score = cell_stack[idx].mean(axis=0)
        vehicle_cell_score_raw = raw_stack[idx].mean(axis=0)
        pack_scores = np.asarray([it["pack_score"] for it in items], dtype=float)
        pack_score = float(pack_scores[idx].mean())
        cell_top_score = segment_risk_from_cell_score(vehicle_cell_score_raw, None)
        vehicle_score = 0.5 * pack_score + 0.5 * cell_top_score
        y_cell = items[0]["y_cell"]
        true_idx = np.where(y_cell > 0)[0]
        order = np.argsort(-vehicle_cell_score)
        ranks = []
        for fi in true_idx:
            pos = np.where(order == fi)[0]
            if len(pos):
                ranks.append(int(pos[0]) + 1)
        best_rank = int(min(ranks)) if ranks else None
        mrr = float(1.0 / best_rank) if best_rank is not None else 0.0
        rows.append({
            "vin_norm": vin,
            "is_fault": is_fault,
            "n_segments": len(items),
            "n_used_segments": len(idx),
            "n_cells": len(y_cell),
            "vehicle_score": vehicle_score,
            "pack_score_mean": pack_score,
            "cell_top_score": cell_top_score,
            "true_fault_cells": ",".join([str(i+1) for i in true_idx.tolist()]),
            "top1_cell": int(order[0] + 1) if len(order) else -1,
            "top3_cells": ",".join([str(i+1) for i in order[:3].tolist()]),
            "top5_cells": ",".join([str(i+1) for i in order[:5].tolist()]),
            "top10_cells": ",".join([str(i+1) for i in order[:10].tolist()]),
            "best_rank": best_rank,
            "mrr": mrr,
            "order": order,
            "y_cell": y_cell,
            "cell_scores": vehicle_cell_score,
        })
    return rows


def calibrate_threshold(calib_records, method=VEHICLE_AGG_METHOD, q=THRESHOLD_QUANTILE):
    rows = aggregate_records_to_vehicles(calib_records, method)
    scores = [float(r["vehicle_score"]) for r in rows if int(r["is_fault"]) == 0]
    if not scores:
        return 0.5
    return float(np.quantile(scores, q))


def compute_vehicle_metrics(rows, threshold):
    y_true = np.asarray([int(r["is_fault"]) for r in rows], dtype=int)
    scores = np.asarray([float(r["vehicle_score"]) for r in rows], dtype=float)
    y_pred = (scores >= threshold).astype(int)
    p, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    normal_mask = y_true == 0
    far = float((y_pred[normal_mask] == 1).mean()) if normal_mask.sum() else float("nan")
    cond_top1, cond_top3, cond_top5, cond_mrr = [], [], [], []
    e2e_top1, e2e_top3, e2e_top5, e2e_mrr = [], [], [], []
    for pred, r in zip(y_pred, rows):
        if int(r["is_fault"]) != 1:
            continue
        true_idx = np.where(r["y_cell"] > 0)[0]
        order = r["order"]
        if len(true_idx) == 0:
            continue
        hit1 = int(any(fi in order[:1] for fi in true_idx))
        hit3 = int(any(fi in order[:3] for fi in true_idx))
        hit5 = int(any(fi in order[:5] for fi in true_idx))
        mrr = float(r["mrr"])
        cond_top1.append(hit1); cond_top3.append(hit3); cond_top5.append(hit5); cond_mrr.append(mrr)
        if pred == 1:
            e2e_top1.append(hit1); e2e_top3.append(hit3); e2e_top5.append(hit5); e2e_mrr.append(mrr)
        else:
            e2e_top1.append(0); e2e_top3.append(0); e2e_top5.append(0); e2e_mrr.append(0.0)
    metrics = {
        "vehicle_precision": float(p),
        "vehicle_recall": float(rec),
        "vehicle_f1": float(f1),
        "vehicle_far": float(far),
        "vehicle_auroc": safe_auc(y_true, scores),
        "vehicle_auprc": safe_auprc(y_true, scores),
        "cond_top1": float(np.mean(cond_top1)) if cond_top1 else 0.0,
        "cond_top3": float(np.mean(cond_top3)) if cond_top3 else 0.0,
        "cond_top5": float(np.mean(cond_top5)) if cond_top5 else 0.0,
        "cond_mrr": float(np.mean(cond_mrr)) if cond_mrr else 0.0,
        "e2e_top1": float(np.mean(e2e_top1)) if e2e_top1 else 0.0,
        "e2e_top3": float(np.mean(e2e_top3)) if e2e_top3 else 0.0,
        "e2e_top5": float(np.mean(e2e_top5)) if e2e_top5 else 0.0,
        "e2e_mrr": float(np.mean(e2e_mrr)) if e2e_mrr else 0.0,
        "n_vehicle": int(len(rows)),
        "n_fault_vehicle": int(y_true.sum()),
        "n_normal_vehicle": int((y_true == 0).sum()),
        "n_flagged_vehicle": int(y_pred.sum()),
    }
    return metrics, y_pred


def make_prediction_rows(rows, y_pred, threshold, extra):
    out = []
    for r, pred in zip(rows, y_pred):
        d = {
            **extra,
            "vin_norm": r["vin_norm"],
            "is_fault": r["is_fault"],
            "pred": int(pred),
            "correct": int(int(pred) == int(r["is_fault"])),
            "vehicle_score": r["vehicle_score"],
            "threshold": threshold,
            "n_segments": r["n_segments"],
            "n_used_segments": r["n_used_segments"],
            "true_fault_cells": r["true_fault_cells"],
            "top1_cell": r["top1_cell"],
            "top3_cells": r["top3_cells"],
            "top5_cells": r["top5_cells"],
            "best_rank": r["best_rank"],
            "mrr": r["mrr"],
        }
        out.append(d)
    return out


def select_score(metrics):
    # 主目标：高AUROC/Recall/F1/Top5，低FAR
    return (
        1.0 * np.nan_to_num(metrics.get("vehicle_auroc", 0.0))
        + 0.4 * np.nan_to_num(metrics.get("vehicle_f1", 0.0))
        + 0.2 * np.nan_to_num(metrics.get("e2e_top5", 0.0))
        - 0.2 * np.nan_to_num(metrics.get("vehicle_far", 0.0))
    )


# =============================================================================
# 10. Run one experiment/combo
# =============================================================================

def run_one(qas_bundle, exp_cfg, combo, normal_adapt_v, normal_calib_v, normal_test_v, out_dir):
    source_cfg = SOURCE_MODELS[exp_cfg["source_key"]]
    use_cd = bool(exp_cfg["use_target_cd_proto"])
    lambda_cd = float(exp_cfg["lambda_target_cd_proto"])
    k_shot = int(combo["k_shot"])
    combo_id = combo["combo_id"]
    run_name = f"{exp_cfg['experiment_name']}__{combo_id}"
    split_seed = int(combo.get("split_seed", SEED + 1000 * k_shot + int(combo.get("repeat_id", 0))))
    method_seed_offset = sum(ord(ch) for ch in exp_cfg.get("seed_key", exp_cfg["experiment_name"])) % 100000
    run_seed = split_seed + method_seed_offset
    set_seed(run_seed)

    print("\n" + "=" * 120)
    print("[RUN]", run_name)
    print("source_key:", exp_cfg["source_key"], "| target_cd_proto:", use_cd, "| lambda_cd:", lambda_cd)
    print("repeat_id:", combo.get("repeat_id"), "| split_seed:", split_seed, "| run_seed:", run_seed)
    print("fault support:", combo["fault_support_vehicles"])
    print("fault test   :", combo["fault_test_vehicles"])
    print("=" * 120)

    train_meta, calib_meta, test_meta, split_info = make_run_split(
        qas_bundle.meta,
        normal_adapt_v,
        normal_calib_v,
        normal_test_v,
        combo,
        seed=split_seed,
    )
    print("train segments:", len(train_meta), "calib:", len(calib_meta), "test:", len(test_meta))

    train_loader = DataLoader(QASDataset(qas_bundle, train_meta), batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)
    calib_loader = DataLoader(QASDataset(qas_bundle, calib_meta), batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)
    test_loader = DataLoader(QASDataset(qas_bundle, test_meta), batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)

    model, source_prototypes = load_source_model(source_cfg)
    set_finetune_params(model)
    cell_pos_weight, pack_pos_weight, weight_info = compute_pos_weights_from_meta(train_meta)
    print("[POS WEIGHTS]")
    print(json.dumps(weight_info, ensure_ascii=False, indent=2))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = -1
    best_score = -1e18
    bad_epochs = 0
    train_log = []

    for epoch in range(1, EPOCHS + 1):
        print("\n" + "-" * 100)
        print(f"[{run_name}] EPOCH {epoch:03d}/{EPOCHS}")
        train_parts = train_one_epoch(model, train_loader, optimizer, source_prototypes, cell_pos_weight, pack_pos_weight, lambda_cd, tag=run_name)

        # Calib inference is expensive. For speed, run it only every EVAL_EVERY_EPOCH epochs,
        # plus epoch 1 and the last epoch. Early stopping still uses training loss to avoid
        # using the test set. Final threshold is recalibrated after loading best_state.
        do_eval = (epoch == 1) or (epoch % EVAL_EVERY_EPOCH == 0) or (epoch == EPOCHS)
        if do_eval:
            calib_records = collect_records(model, calib_loader, tag=f"{run_name}_calib_e{epoch}")
            threshold = calibrate_threshold(calib_records, VEHICLE_AGG_METHOD, THRESHOLD_QUANTILE)
        else:
            threshold = float("nan")
            print(f"[SKIP CALIB INFERENCE] epoch={epoch}, EVAL_EVERY_EPOCH={EVAL_EVERY_EPOCH}", flush=True)

        # 用 test 监控会泄漏。这里使用 negative train loss 做早停基础；
        # 最终仍会重新使用 calib set 校准阈值，并在独立 test set 上评价。
        score = -float(train_parts.get("loss", 0.0))
        train_log.append({
            "run_name": run_name,
            "epoch": epoch,
            "threshold": threshold,
            "earlystop_score": score,
            **train_parts,
        })
        if score > best_score + MIN_DELTA:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            best_state = copy.deepcopy(model.state_dict())
            print(f"[BEST UPDATED] epoch={epoch}, score={best_score:.6f}")
        else:
            bad_epochs += 1
            print(f"[EARLY STOP CHECK] no improvement {bad_epochs}/{PATIENCE}, best_epoch={best_epoch}")
        if bad_epochs >= PATIENCE:
            print(f"[EARLY STOP] stop at epoch={epoch}, best_epoch={best_epoch}")
            break

    model.load_state_dict(best_state)
    calib_records = collect_records(model, calib_loader, tag=f"{run_name}_final_calib")
    test_records = collect_records(model, test_loader, tag=f"{run_name}_final_test")
    threshold = calibrate_threshold(calib_records, VEHICLE_AGG_METHOD, THRESHOLD_QUANTILE)
    test_rows = aggregate_records_to_vehicles(test_records, VEHICLE_AGG_METHOD)
    metrics, y_pred = compute_vehicle_metrics(test_rows, threshold)

    metric_row = {
        "run_name": run_name,
        "experiment_name": exp_cfg["experiment_name"],
        "source_key": exp_cfg["source_key"],
        "source_display_name": source_cfg["display_name"],
        "lambda_source_proto": source_cfg["lambda_source_proto"],
        "use_target_cd_proto": int(use_cd),
        "lambda_target_cd_proto": lambda_cd,
        "target_cd_weighting": TARGET_CD_WEIGHTING_NAME if use_cd else "none",
        "k_shot": k_shot,
        "combo_id": combo_id,
        "repeat_id": int(combo.get("repeat_id", -1)),
        "split_seed": int(split_seed),
        "best_epoch": best_epoch,
        "threshold": threshold,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "vehicle_agg_method": VEHICLE_AGG_METHOD,
        **metrics,
    }
    print(
        f"\n[FINAL TEST] {run_name} | AUROC={metrics['vehicle_auroc']:.4f} | AUPRC={metrics['vehicle_auprc']:.4f} | "
        f"recall={metrics['vehicle_recall']:.4f} | FAR={metrics['vehicle_far']:.4f} | F1={metrics['vehicle_f1']:.4f} | "
        f"Top1={metrics['e2e_top1']:.4f} | Top5={metrics['e2e_top5']:.4f} | n={metrics['n_vehicle']}"
    )

    extra = {k: metric_row[k] for k in [
        "run_name", "experiment_name", "source_key", "lambda_source_proto", "use_target_cd_proto",
        "lambda_target_cd_proto", "target_cd_weighting", "k_shot", "combo_id", "repeat_id", "split_seed"
    ]}
    pred_rows = make_prediction_rows(test_rows, y_pred, threshold, extra)

    split_row = {
        "run_name": run_name,
        "experiment_name": exp_cfg["experiment_name"],
        "source_key": exp_cfg["source_key"],
        "use_target_cd_proto": int(use_cd),
        "k_shot": k_shot,
        "combo_id": combo_id,
        "repeat_id": int(combo.get("repeat_id", -1)),
        "split_seed": int(split_seed),
        "run_seed": run_seed,
        **{k: ";".join(map(str, v)) if isinstance(v, list) else v for k, v in split_info.items()},
    }

    run_dir = Path(out_dir) / "per_run" / exp_cfg["experiment_name"] / combo_id
    ensure_dir(run_dir)
    pd.DataFrame(train_log).to_csv(run_dir / f"{run_name}_train_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pred_rows).to_csv(run_dir / f"{run_name}_vehicle_predictions.csv", index=False, encoding="utf-8-sig")
    if SAVE_DIAGNOSTICS:
        diag_extra = {
            "run_name": run_name,
            "experiment_name": exp_cfg["experiment_name"],
            "source_key": exp_cfg["source_key"],
            "lambda_source_proto": source_cfg["lambda_source_proto"],
            "use_target_cd_proto": int(use_cd),
            "lambda_target_cd_proto": lambda_cd,
            "target_cd_weighting": TARGET_CD_WEIGHTING_NAME if use_cd else "none",
            "k_shot": k_shot,
            "combo_id": combo_id,
            "repeat_id": int(combo.get("repeat_id", -1)),
            "split_seed": int(split_seed),
            "best_epoch": best_epoch,
        }
        proto_diag = prototype_diagnostics(model, source_prototypes, diag_extra)
        margin_rows = []
        margin_rows.extend(collect_margin_diagnostics(model, train_loader, source_prototypes, "train", diag_extra))
        margin_rows.extend(collect_margin_diagnostics(model, calib_loader, source_prototypes, "calib", diag_extra))
        margin_rows.extend(collect_margin_diagnostics(model, test_loader, source_prototypes, "test", diag_extra))
        pd.DataFrame([proto_diag]).to_csv(run_dir / f"{run_name}_prototype_diagnostics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(margin_rows).to_csv(run_dir / f"{run_name}_margin_diagnostics.csv", index=False, encoding="utf-8-sig")
    if SAVE_FINETUNED_MODELS:
        torch.save({
            "model_state": model.state_dict(),
            "source_key": exp_cfg["source_key"],
            "use_target_cd_proto": use_cd,
            "combo": combo,
            "metric": metric_row,
        }, run_dir / f"{run_name}_finetuned.pt")
    return metric_row, pred_rows, split_row


# =============================================================================
# 11. Main
# =============================================================================

def main():
    global RESULT_DIR, SOURCE_MODELS, K_SHOTS, N_REPEATS
    args = settings("qas")
    RESULT_DIR = str(args.output)
    SOURCE_MODELS = source_models(args.checkpoint)
    K_SHOTS = [args.k] if args.k else [1, 2]
    N_REPEATS = args.repeats
    for cfg, part in zip(QAS_PARTS, ("normal", "fault")):
        folder = args.data.resolve() / part
        cfg["npz"] = str(folder / Path(cfg["npz"]).name)
        cfg["root_candidates"] = [str(folder)]
    torch.backends.cudnn.benchmark = not args.deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(SEED)
    out_dir = ensure_dir(RESULT_DIR)
    print("=" * 120)
    print("[QAS SELF-DISCHARGE PROTOTYPE TRANSFER: JOINT MWPA]")
    print("DEVICE:", DEVICE)
    print("RESULT_DIR:", RESULT_DIR)
    print("K_SHOTS:", K_SHOTS)
    print("N_REPEATS:", N_REPEATS)
    print("DEBUG_MAX_COMBINATIONS:", DEBUG_MAX_COMBINATIONS)
    print("TARGET_CD_WEIGHTING:", TARGET_CD_WEIGHTING_NAME, "| gamma=", RELIABILITY_WEIGHT_GAMMA)
    print("TRAIN_BATCH_SIZE:", TRAIN_BATCH_SIZE, "EVAL_BATCH_SIZE:", EVAL_BATCH_SIZE)
    print("EPOCHS:", EPOCHS, "PATIENCE:", PATIENCE, "EVAL_EVERY_EPOCH:", EVAL_EVERY_EPOCH)
    print("SEGMENT_LIMITS:", {
        "MAX_NORMAL_ADAPT_SEGMENTS_TOTAL": MAX_NORMAL_ADAPT_SEGMENTS_TOTAL,
        "MAX_FAULT_SUPPORT_SEGMENTS_PER_VEHICLE": MAX_FAULT_SUPPORT_SEGMENTS_PER_VEHICLE,
        "MAX_CALIB_SEGMENTS_PER_VEHICLE": MAX_CALIB_SEGMENTS_PER_VEHICLE,
        "MAX_TEST_SEGMENTS_PER_VEHICLE": MAX_TEST_SEGMENTS_PER_VEHICLE,
        "MAX_CALIB_SEGMENTS_TOTAL": MAX_CALIB_SEGMENTS_TOTAL,
        "MAX_NORMAL_TEST_SEGMENTS_TOTAL": MAX_NORMAL_TEST_SEGMENTS_TOTAL,
        "MAX_FAULT_TEST_SEGMENTS_PER_VEHICLE": MAX_FAULT_TEST_SEGMENTS_PER_VEHICLE,
    })
    print("EXPERIMENTS:")
    print(json.dumps(EXPERIMENTS, ensure_ascii=False, indent=2))
    print("=" * 120)

    for key, cfg in SOURCE_MODELS.items():
        print(f"[SOURCE CHECK] {key}")
        print(" checkpoint:", cfg["checkpoint"], "exists=", os.path.exists(cfg["checkpoint"]))

        if not os.path.exists(cfg["checkpoint"]):
            raise FileNotFoundError(cfg["checkpoint"])

    qas_bundle = load_qas_bundle(QAS_PARTS)
    audit_qas_fault_labels(qas_bundle, out_dir)

    normal_meta = qas_bundle.meta[qas_bundle.meta["label"] == 0].copy()
    fault_meta = qas_bundle.meta[qas_bundle.meta["label"] == 1].copy()
    normal_adapt_v, normal_calib_v, normal_test_v = split_normal_vehicles(normal_meta, SEED)
    print("\n[NORMAL VEHICLE SPLIT]")
    print("adapt:", len(normal_adapt_v), "calib:", len(normal_calib_v), "test:", len(normal_test_v))
    print("[FAULT VEHICLES]")
    print(sorted(fault_meta["vin_norm"].astype(str).unique().tolist()))

    all_combos = []
    for k in K_SHOTS:
        combos = build_kshot_combinations(qas_bundle.meta, k, SEED)
        all_combos.extend(combos)
        print(f"[K-SHOT COMBOS] k={k}, n={len(combos)}")
        for c in combos[:10]:
            print(" ", c["combo_id"], "support=", c["fault_support_vehicles"], "test=", c["fault_test_vehicles"])

    metrics_partial_path = Path(out_dir) / "qas_sd_proto_transfer_metrics_all_partial.csv"
    preds_partial_path = Path(out_dir) / "qas_sd_proto_transfer_vehicle_predictions_all_partial.csv"
    split_partial_path = Path(out_dir) / "qas_sd_proto_transfer_split_log_partial.csv"

    all_metrics, all_preds, split_logs = [], [], []
    completed_run_names = set()
    if RESUME_PARTIAL and metrics_partial_path.exists():
        existing_metrics = pd.read_csv(metrics_partial_path)
        all_metrics = existing_metrics.to_dict("records")
        completed_run_names = set(existing_metrics["run_name"].astype(str))
        print(f"[RESUME] loaded {len(all_metrics)} completed runs")
    if RESUME_PARTIAL and preds_partial_path.exists():
        all_preds = pd.read_csv(preds_partial_path).to_dict("records")
        print(f"[RESUME] loaded {len(all_preds)} prediction rows")
    if RESUME_PARTIAL and split_partial_path.exists():
        split_logs = pd.read_csv(split_partial_path).to_dict("records")

    for combo in all_combos:
        for exp_cfg in EXPERIMENTS:
            expected_run_name = f"{exp_cfg['experiment_name']}__{combo['combo_id']}"
            if expected_run_name in completed_run_names:
                print("[RESUME SKIP]", expected_run_name)
                continue
            m, preds, split_row = run_one(qas_bundle, exp_cfg, combo, normal_adapt_v, normal_calib_v, normal_test_v, out_dir)
            all_metrics.append(m)
            all_preds.extend(preds)
            split_logs.append(split_row)
            completed_run_names.add(m["run_name"])
            # 增量保存，防止中途断掉丢结果
            pd.DataFrame(all_metrics).drop_duplicates("run_name", keep="last").to_csv(
                metrics_partial_path, index=False, encoding="utf-8-sig"
            )
            pd.DataFrame(all_preds).drop_duplicates(
                ["run_name", "vin_norm"], keep="last"
            ).to_csv(preds_partial_path, index=False, encoding="utf-8-sig")
            pd.DataFrame(split_logs).drop_duplicates("run_name", keep="last").to_csv(
                split_partial_path, index=False, encoding="utf-8-sig"
            )

    metrics_df = pd.DataFrame(all_metrics).drop_duplicates("run_name", keep="last")
    metrics_df["method"] = "MWPA"
    preds_df = pd.DataFrame(all_preds).drop_duplicates(["run_name", "vin_norm"], keep="last")
    split_df = pd.DataFrame(split_logs).drop_duplicates("run_name", keep="last")

    metrics_path = Path(out_dir) / "qas_sd_proto_transfer_metrics_all.csv"
    preds_path = Path(out_dir) / "qas_sd_proto_transfer_vehicle_predictions_all.csv"
    split_path = Path(out_dir) / "qas_sd_proto_transfer_split_log.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")
    split_df.to_csv(split_path, index=False, encoding="utf-8-sig")

    group_cols = ["method", "source_key", "lambda_source_proto", "use_target_cd_proto", "lambda_target_cd_proto", "target_cd_weighting", "k_shot"]
    metric_cols = [
        "vehicle_auroc", "vehicle_auprc", "vehicle_recall", "vehicle_far", "vehicle_precision", "vehicle_f1",
        "cond_top1", "cond_top3", "cond_top5", "cond_mrr", "e2e_top1", "e2e_top3", "e2e_top5", "e2e_mrr",
    ]
    summary = metrics_df.groupby(group_cols)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in summary.columns]
    summary_path = Path(out_dir) / "qas_sd_proto_transfer_summary_mean_std.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    core_cols = ["vehicle_auroc", "vehicle_auprc", "vehicle_f1", "e2e_top5"]
    core_summary = metrics_df.groupby(["method", "k_shot"])[core_cols].agg(["mean", "std"]).reset_index()
    core_summary.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in core_summary.columns]
    core_summary_path = Path(out_dir) / "qas_sd_proto_transfer_core4_summary_mean_std.csv"
    core_summary.to_csv(core_summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("[SUMMARY MEAN ± STD]")
    show_cols = [
        "method", "source_key", "lambda_source_proto", "use_target_cd_proto", "k_shot",
        "vehicle_auroc_mean", "vehicle_auprc_mean", "vehicle_f1_mean", "e2e_top5_mean",
    ]
    print(summary[show_cols].to_string(index=False))
    print("\n[CORE4 SUMMARY MEAN ± STD]")
    print(core_summary.to_string(index=False))
    print("\n[SAVED]")
    print("metrics:", metrics_path)
    print("summary:", summary_path)
    print("core4 summary:", core_summary_path)
    print("predictions:", preds_path)
    print("split log:", split_path)


if __name__ == "__main__":
    main()
