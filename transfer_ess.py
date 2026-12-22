"""Joint MWPA ESS main transfer experiment. Run with --help for local paths."""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import math
import copy
import random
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
from features import ess_z as robust_z_per_segment

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0
# Recovered from the original first-batch training log. The historical script
# used a process-dependent hash of the experiment name for this offset.
ESS_SEED_OFFSET = 7639
K_SHOTS = [1, 3, 5]
N_REPEATS = 10
DEBUG_MAX_RUNS = None         # 例如设为 2 可先测试两个 split；正式 None

# 正常簇划分：normal_adapt 用于训练，normal_calib 只用于阈值，normal_test 只用于 FAR 测试。
N_NORMAL_ADAPT_CLUSTERS = 6  # Upper bound; actual counts follow the original split.
N_NORMAL_CALIB_CLUSTERS = 5
N_NORMAL_TEST_CLUSTERS = 5
USE_VIN_NORM_ISOLATION = True

RAW_LEN_MIN = 200

# 原始 ESS 实验的每簇片段上限。
MAX_NORMAL_ADAPT_SEGMENTS_PER_CLUSTER = 50
MAX_FAULT_SUPPORT_SEGMENTS_PER_CLUSTER = 50
MAX_CALIB_SEGMENTS_PER_CLUSTER =10
MAX_TEST_SEGMENTS_PER_CLUSTER = 10

# Training
# ESS 每段有 416 个电芯，显存开销远大于 QAS/CH。
# 默认显存安全配置；16GB GPU 建议先保持 TRAIN=1, EVAL=2。
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 2
EPOCHS = 8
PATIENCE = 2
MIN_DELTA = 1e-4
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
EVAL_EVERY_EPOCH = 4
TRAIN_PRINT_EVERY = 5
INFER_PRINT_EVERY = 5

# Memory-safe settings
# cell_encoder 按 B*N 个电芯序列分块前向，避免一次性把 416 个电芯 × batch 全部送入 CNN-LSTM。
CELL_ENCODER_CHUNK_SIZE = 128
CLEAR_CUDA_CACHE_EACH_RUN = True

# Target adaptation parameters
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

# Source model structure，必须和 CH 自放电源域训练代码一致
CELL_IN_CHANNELS = 3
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
CLUSTER_AGG_METHOD = "top20_segment"       # all_mean / top10_segment / top20_segment
USE_ROBUST_CELL_SCORE_FOR_LOCALIZATION = True
SAVE_TOP_N_CELLS = 30
SAVE_FINETUNED_MODELS = False
SAVE_DIAGNOSTICS = True


# =============================================================================
# 2. Utils
# =============================================================================


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(average_precision_score(y_true, y_score))


def to_scalar_str(x):
    arr = np.asarray(x)
    v = arr.item() if arr.shape == () else arr.reshape(-1)[0]
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    return str(v)


def parse_fault_cells_from_any(x):
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    s = str(x).strip()
    if s == "" or s.lower() in ["nan", "none", "null"]:
        return []
    s = s.replace("[", "").replace("]", "").replace("，", ",").replace(";", ",")
    out = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            out.append(int(float(p)))
        except Exception:
            pass
    return out


def resolve_path(p, ess_out_dir, *args, **kwargs):
    # All metadata rows use relative paths to the original NPY arrays.
    return str(Path(ess_out_dir) / str(p).replace(chr(92), "/"))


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
    return float(np.mean(np.sort(s)[-topk:]))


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
    raise ValueError(f"Unknown CLUSTER_AGG_METHOD: {method}")


def infer_fault_type(row):
    for c in ["fault_type", "fault_name", "label_name", "type", "source_domain"]:
        if c in row.index and pd.notna(row[c]):
            s = str(row[c])
            if s and s.lower() not in ["nan", "none", "null"]:
                return s
    return "normal" if int(row.get("is_fault", 0)) == 0 else "fault"


# =============================================================================
# 3. ESS dataset
# =============================================================================

class ESSPathCacheAccessor:
    def __init__(self, npz_path, ess_out_dir, shard_root_override=None, max_cache_files=256):
        self.npz_path = npz_path
        self.ess_out_dir = ess_out_dir
        self.max_cache_files = max_cache_files
        self.npz_dir = ess_out_dir
        self.shard_root_override = shard_root_override
        self.shard_root = shard_root_override
        self.file_cache = OrderedDict()

    def _resolve_row_path(self, row, col):
        if col not in row.index:
            return None
        p = row[col]
        if p is None:
            return None
        if isinstance(p, float) and np.isnan(p):
            return None
        p = str(p).strip()
        if p == "" or p.lower() in ["nan", "none", "null"]:
            return None
        return resolve_path(
            p,
            self.ess_out_dir,
            self.shard_root,
            npz_dir=self.npz_dir,
            shard_root_override=self.shard_root_override,
        )

    def _load_npy_cached(self, path):
        if path is None:
            return None
        if not os.path.exists(path):
            msg = (
                f"npy 文件不存在: {path}\n"
                "说明：metadata/npz 已找到，但外部分片 .npy 的 shard_root 路径没有映射成功。\n"
                "处理：请把代码顶部 SHARD_ROOT_OVERRIDE 改成真实 shards 文件夹，例如：\n"
                "Check the ESS input directory."
            )
            raise FileNotFoundError(msg)
        if path in self.file_cache:
            arr = self.file_cache.pop(path)
            self.file_cache[path] = arr
            return arr
        arr = np.load(path, allow_pickle=False)
        self.file_cache[path] = arr
        while len(self.file_cache) > self.max_cache_files:
            self.file_cache.popitem(last=False)
        return arr

    def get(self, row):
        x_path = self._resolve_row_path(row, "x_path")
        if x_path is None:
            raise KeyError("metadata 当前行没有 x_path。")
        X = np.asarray(self._load_npy_cached(x_path), dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"X 期望 [T,N,C]，实际 {X.shape}, path={x_path}")
        N = X.shape[1]

        y_cell = None
        p = self._resolve_row_path(row, "y_cell_path")
        if p is not None and os.path.exists(p):
            y_cell = np.asarray(self._load_npy_cached(p), dtype=np.int64)
            if y_cell.ndim == 0:
                y_cell = np.zeros(N, dtype=np.int64)
            y_cell = (y_cell.reshape(-1)[:N] > 0).astype(np.int64)

        y_cell_mask = None
        p = self._resolve_row_path(row, "y_cell_mask_path")
        if p is not None and os.path.exists(p):
            y_cell_mask = np.asarray(self._load_npy_cached(p), dtype=np.float32)
            if y_cell_mask.ndim == 0:
                y_cell_mask = np.ones(N, dtype=np.float32)
            y_cell_mask = (y_cell_mask.reshape(-1)[:N] > 0)

        return X, y_cell, y_cell_mask


class ESSFullChargeDataset(Dataset):
    def __init__(self, accessor, meta):
        self.accessor = accessor
        self.meta = meta.reset_index(drop=True)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[int(idx)]
        X, y_cell, y_cell_mask = self.accessor.get(row)
        N = X.shape[1]
        is_fault = int(row["is_fault"])
        if y_cell is None:
            y_cell = np.zeros(N, dtype=np.int64)
            if is_fault == 1 and "fault_cells" in row.index:
                for c in parse_fault_cells_from_any(row["fault_cells"]):
                    j = c - 1
                    if 0 <= j < N:
                        y_cell[j] = 1
        else:
            y_cell = np.asarray(y_cell, dtype=np.int64).reshape(-1)[:N]
        if is_fault == 0:
            y_cell[:] = 0
        if y_cell_mask is None:
            y_cell_mask = np.ones(N, dtype=bool)
        else:
            y_cell_mask = np.asarray(y_cell_mask, dtype=bool).reshape(-1)[:N]
        if is_fault == 1:
            for j in np.where(y_cell > 0)[0]:
                if 0 <= j < N:
                    y_cell_mask[j] = True
        sample_id = str(row["sample_id"]) if "sample_id" in row.index else str(int(row["sample_index"]))
        return {
            "X_cell": X.astype(np.float32),
            "y_pack": is_fault,
            "y_cell": y_cell.astype(np.int64),
            "y_cell_mask": y_cell_mask.astype(bool),
            "sample_index": int(row["sample_index"]),
            "sample_id": sample_id,
            "vin_norm": str(row["vin_norm"]),
            "cluster_uid": str(row["cluster_uid"]),
            "is_fault": is_fault,
            "fault_type": str(row.get("fault_type_for_eval", infer_fault_type(row))),
            "n_cells": int(N),
        }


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
    sample_indices, sample_ids, vins, cluster_uids, fault_types, n_cells = [], [], [], [], [], []
    for b, item in enumerate(batch):
        X = item["X_cell"]
        N = X.shape[1]
        X_pad[b, :, :N, :] = X
        valid_mask[b, :N] = True
        y_pack[b] = int(item["y_pack"])
        y_cell[b, :N] = item["y_cell"]
        y_cell_mask[b, :N] = item["y_cell_mask"]
        sample_indices.append(int(item["sample_index"]))
        sample_ids.append(str(item["sample_id"]))
        vins.append(str(item["vin_norm"]))
        cluster_uids.append(str(item["cluster_uid"]))
        fault_types.append(str(item["fault_type"]))
        n_cells.append(int(N))
    return {
        "X_cell": torch.tensor(X_pad, dtype=torch.float32),
        "valid_mask": torch.tensor(valid_mask, dtype=torch.bool),
        "y_pack": torch.tensor(y_pack, dtype=torch.long),
        "y_cell": torch.tensor(y_cell, dtype=torch.long),
        "y_cell_mask": torch.tensor(y_cell_mask, dtype=torch.bool),
        "sample_index": sample_indices,
        "sample_id": sample_ids,
        "vin_norm": vins,
        "cluster_uid": cluster_uids,
        "fault_type": fault_types,
        "n_cells": n_cells,
    }


def infer_ess_domain(meta):
    meta = meta.copy()
    if "sample_index" not in meta.columns:
        meta["sample_index"] = np.arange(len(meta))
    if "vin_norm" not in meta.columns:
        if "cluster_id" in meta.columns:
            meta["vin_norm"] = meta["cluster_id"].astype(str)
        elif "ess_origin" in meta.columns:
            meta["vin_norm"] = meta["ess_origin"].astype(str)
        else:
            raise ValueError("metadata 中找不到 vin_norm / cluster_id / ess_origin。")
    if "y_binary" in meta.columns:
        meta["is_fault"] = (meta["y_binary"].astype(int) > 0).astype(int)
    elif "label" in meta.columns:
        meta["is_fault"] = (meta["label"].astype(int) > 0).astype(int)
    elif "source_domain" in meta.columns:
        s = meta["source_domain"].astype(str).str.lower()
        meta["is_fault"] = s.str.contains("fault|故障|abnormal").astype(int)
    else:
        raise ValueError("metadata 中找不到 y_binary / label / source_domain，无法区分正常和故障。")
    meta["cluster_uid"] = np.where(meta["is_fault"].values == 1, "fault__", "normal__") + meta["vin_norm"].astype(str)
    meta["fault_type_for_eval"] = meta.apply(infer_fault_type, axis=1)
    if "raw_len" in meta.columns:
        before = len(meta)
        meta = meta[meta["raw_len"].astype(float) >= RAW_LEN_MIN].copy()
        print(f"[FILTER] raw_len >= {RAW_LEN_MIN}: {before} -> {len(meta)}")
    return meta.reset_index(drop=True)


def limit_segments_per_cluster(meta, max_per_cluster=None, seed=42):
    if max_per_cluster is None:
        return meta.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for cid, g in meta.groupby("cluster_uid"):
        if len(g) <= max_per_cluster:
            rows.append(g)
        else:
            idx = rng.choice(g.index.values, size=max_per_cluster, replace=False)
            rows.append(g.loc[idx])
    return pd.concat(rows, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# =============================================================================
# 4. Model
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

    def encode_cell_sequences(self, x):
        """Memory-safe cell encoder forward.

        x: [B*N, T, C]. ESS has N=416, so even small batches can create
        large CNN/LSTM activations. Chunking keeps peak CUDA memory low.
        """
        chunk = int(CELL_ENCODER_CHUNK_SIZE) if CELL_ENCODER_CHUNK_SIZE else 0
        if chunk <= 0 or x.shape[0] <= chunk:
            return self.cell_encoder(x)
        outs = []
        for st in range(0, x.shape[0], chunk):
            outs.append(self.cell_encoder(x[st:st + chunk]))
        return torch.cat(outs, dim=0)

    def forward(self, X_cell, valid_mask):
        B, T, N, C = X_cell.shape
        x = X_cell.permute(0, 2, 1, 3).contiguous().view(B * N, T, C)
        if FREEZE_CELL_ENCODER and FREEZE_TRANSFORMER:
            with torch.no_grad():
                h = self.encode_cell_sequences(x)
                H = h.view(B, N, self.d_model)
                H_rel = self.cell_transformer(H, src_key_padding_mask=~valid_mask)
            H_rel = H_rel.detach()
        elif FREEZE_CELL_ENCODER and (not FREEZE_TRANSFORMER):
            with torch.no_grad():
                h = self.encode_cell_sequences(x)
            H = h.view(B, N, self.d_model).detach()
            H_rel = self.cell_transformer(H, src_key_padding_mask=~valid_mask)
        else:
            h = self.encode_cell_sequences(x)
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


def resolve_source_checkpoint(source_cfg):
    """在多个常见目录中自动寻找 CH 源域 checkpoint。"""
    p0 = source_cfg.get("checkpoint", "")
    if p0 and os.path.exists(p0):
        return p0
    rel = source_cfg.get("checkpoint_rel", None)
    if rel:
        for root in SOURCE_ROOT_CANDIDATES:
            cand = os.path.join(root, rel)
            if os.path.exists(cand):
                return cand
    # 兜底：按文件名在候选 root 下一层搜索，避免路径双层嵌套导致找不到。
    filename = os.path.basename(p0) if p0 else (os.path.basename(rel) if rel else "")
    if filename:
        for root in SOURCE_ROOT_CANDIDATES:
            root_p = Path(root)
            if root_p.exists():
                hits = list(root_p.rglob(filename))
                if hits:
                    return str(hits[0])
    return p0

def load_source_model(source_cfg):
    model = SelfDischargePrototypeModel(cell_in_channels=CELL_IN_CHANNELS, d_model=D_MODEL, d_proto=D_PROTO).to(DEVICE)
    ckpt_path = source_cfg.get("checkpoint_resolved", None) or resolve_source_checkpoint(source_cfg)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Source checkpoint not found: {ckpt_path}\n"
            f"请检查 SOURCE_ROOT_CANDIDATES 或 SOURCE_MODELS['checkpoint']。"
        )

    state = load_ch(ckpt_path, DEVICE)
    missing, unexpected = model.load_state_dict(state, strict=True)
    print("\n[LOAD SOURCE MODEL]")
    print("ckpt:", ckpt_path)
    print("missing keys:", len(missing), "unexpected keys:", len(unexpected))
    return model, model.normalized_prototypes().detach().clone()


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
# 5. Losses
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
    loss = LAMBDA_PACK * loss_pack + LAMBDA_CELL * loss_cell + LAMBDA_RANK * loss_rank + LAMBDA_NORMAL_SUPPRESS * loss_norm + lambda_cd_proto * loss_cd
    parts = {
        "loss": float(loss.detach().cpu()),
        "pack": float(loss_pack.detach().cpu()),
        "cell": float(loss_cell.detach().cpu()),
        "rank": float(loss_rank.detach().cpu()),
        "norm": float(loss_norm.detach().cpu()),
        "cd_proto": float(loss_cd.detach().cpu()),
    }
    parts.update(cd_info)
    return loss, parts


def compute_pos_weights_from_meta(meta):
    cell_pos = 0
    cell_neg = 0
    for _, row in meta.iterrows():
        n = int(row.get("n_cells", 128)) if pd.notna(row.get("n_cells", 128)) else 128
        if int(row["is_fault"]) == 1:
            pos_cells = parse_fault_cells_from_any(row["fault_cells"]) if "fault_cells" in row.index else []
            p = len(pos_cells) if len(pos_cells) > 0 else 1
            p = max(1, min(p, n))
            cell_pos += p
            cell_neg += max(n - p, 1)
        else:
            cell_neg += n
    cell_pos = max(cell_pos, 1)
    cell_neg = max(cell_neg, 1)
    pack_pos = max(int((meta["is_fault"].astype(int) == 1).sum()), 1)
    pack_neg = max(int((meta["is_fault"].astype(int) == 0).sum()), 1)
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
# 6. Split construction
# =============================================================================

def make_fewshot_split(normal_meta, fault_meta, k_shot, repeat_id):
    run_seed = SEED + 1000 * int(k_shot) + int(repeat_id)
    rng = np.random.default_rng(run_seed)
    normal_clusters_all = sorted(normal_meta["cluster_uid"].unique().tolist())
    fault_clusters = sorted(fault_meta["cluster_uid"].unique().tolist())
    if k_shot <= 0:
        support_fault_clusters = []
    else:
        k = min(int(k_shot), max(1, len(fault_clusters) - 1))
        support_fault_clusters = rng.choice(fault_clusters, size=k, replace=False).tolist()
    test_fault_clusters = [c for c in fault_clusters if c not in set(support_fault_clusters)]

    support_fault_vins = set()
    if support_fault_clusters:
        support_fault_vins = set(fault_meta.loc[fault_meta["cluster_uid"].isin(support_fault_clusters), "vin_norm"].astype(str).unique())
    if USE_VIN_NORM_ISOLATION and support_fault_vins:
        normal_safe = normal_meta[~normal_meta["vin_norm"].astype(str).isin(support_fault_vins)].copy()
    else:
        normal_safe = normal_meta.copy()
    normal_clusters = sorted(normal_safe["cluster_uid"].unique().tolist())
    if len(normal_clusters) < 3:
        raise ValueError(f"normal clusters too few after isolation: {len(normal_clusters)}")
    rng.shuffle(normal_clusters)
    n_test = min(N_NORMAL_TEST_CLUSTERS, max(1, len(normal_clusters) - 2))
    normal_test_clusters = normal_clusters[:n_test]
    remaining = normal_clusters[n_test:]
    n_calib = min(N_NORMAL_CALIB_CLUSTERS, max(1, len(remaining) - 1))
    normal_calib_clusters = remaining[:n_calib]
    remaining2 = remaining[n_calib:]
    n_adapt = min(N_NORMAL_ADAPT_CLUSTERS, len(remaining2))
    normal_adapt_clusters = remaining2[:n_adapt]
    if not normal_adapt_clusters:
        normal_adapt_clusters = normal_calib_clusters[:1]

    normal_adapt_meta = normal_safe[normal_safe["cluster_uid"].isin(normal_adapt_clusters)].copy()
    normal_calib_meta = normal_safe[normal_safe["cluster_uid"].isin(normal_calib_clusters)].copy()
    normal_test_meta = normal_safe[normal_safe["cluster_uid"].isin(normal_test_clusters)].copy()
    support_fault_meta = fault_meta[fault_meta["cluster_uid"].isin(support_fault_clusters)].copy()
    test_fault_meta = fault_meta[fault_meta["cluster_uid"].isin(test_fault_clusters)].copy()

    normal_adapt_meta = limit_segments_per_cluster(normal_adapt_meta, MAX_NORMAL_ADAPT_SEGMENTS_PER_CLUSTER, run_seed)
    support_fault_meta = limit_segments_per_cluster(support_fault_meta, MAX_FAULT_SUPPORT_SEGMENTS_PER_CLUSTER, run_seed)
    normal_calib_meta = limit_segments_per_cluster(normal_calib_meta, MAX_CALIB_SEGMENTS_PER_CLUSTER, run_seed)
    normal_test_meta = limit_segments_per_cluster(normal_test_meta, MAX_TEST_SEGMENTS_PER_CLUSTER, run_seed)
    test_fault_meta = limit_segments_per_cluster(test_fault_meta, MAX_TEST_SEGMENTS_PER_CLUSTER, run_seed)

    train_meta = pd.concat([normal_adapt_meta, support_fault_meta], axis=0, ignore_index=True).sample(frac=1.0, random_state=run_seed).reset_index(drop=True)
    calib_meta = normal_calib_meta.reset_index(drop=True)
    test_meta = pd.concat([normal_test_meta, test_fault_meta], axis=0, ignore_index=True).reset_index(drop=True)

    combo_id = f"k{k_shot}_rep{repeat_id:02d}"
    split_info = {
        "combo_id": combo_id,
        "run_seed": run_seed,
        "normal_adapt_clusters": sorted(normal_adapt_clusters),
        "normal_calib_clusters": sorted(normal_calib_clusters),
        "normal_test_clusters": sorted(normal_test_clusters),
        "support_fault_clusters": sorted(support_fault_clusters),
        "test_fault_clusters": sorted(test_fault_clusters),
        "removed_normal_clusters_due_to_vin": sorted(set(normal_clusters_all) - set(normal_clusters)),
        "n_train_segments": len(train_meta),
        "n_calib_segments": len(calib_meta),
        "n_test_segments": len(test_meta),
    }
    return train_meta, calib_meta, test_meta, split_info


# =============================================================================
# 7. Train / inference / metrics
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
                f"cell={parts['cell']:.4f} | rank={parts['rank']:.4f} | cd={parts['cd_proto']:.4f} | "
                f"cd_w={parts['cd_weight_mean']:.3f}/{parts['cd_weight_min']:.3f}-{parts['cd_weight_max']:.3f} | "
                f"norm={parts['norm']:.4f}",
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
                "cluster_uid": batch0["cluster_uid"][i],
                "vin_norm": batch0["vin_norm"][i],
                "sample_id": batch0["sample_id"][i],
                "sample_index": batch0["sample_index"][i],
                "is_fault": int(y_pack_np[i]),
                "fault_type": batch0["fault_type"][i],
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

            src_pos = mean_or_nan(src_margin[i], pos)
            src_neg = mean_or_nan(src_margin[i], neg)
            tgt_pos = mean_or_nan(tgt_margin[i], pos)
            tgt_neg = mean_or_nan(tgt_margin[i], neg)
            row = dict(extra)
            row.update({
                "split": split_name,
                "cluster_uid": batch0["cluster_uid"][i],
                "vin_norm": batch0["vin_norm"][i],
                "sample_id": batch0["sample_id"][i],
                "sample_index": batch0["sample_index"][i],
                "fault_type": batch0["fault_type"][i],
                "y_pack": int(y_pack_np[i]),
                "n_valid_cells": int(valid.sum()),
                "n_fault_cells": int(pos.sum()),
                "src_margin_all_mean": mean_or_nan(src_margin[i], valid),
                "src_margin_neg_mean": src_neg,
                "src_margin_pos_mean": src_pos,
                "tgt_margin_all_mean": mean_or_nan(tgt_margin[i], valid),
                "tgt_margin_neg_mean": tgt_neg,
                "tgt_margin_pos_mean": tgt_pos,
                "src_margin_gap_pos_minus_neg": src_pos - src_neg,
                "tgt_margin_gap_pos_minus_neg": tgt_pos - tgt_neg,
            })
            rows.append(row)
    return rows


def aggregate_records_to_clusters(records, method=CLUSTER_AGG_METHOD):
    groups = defaultdict(list)
    for r in records:
        groups[str(r["cluster_uid"])].append(r)
    rows = []
    for cid, items in groups.items():
        items = sorted(items, key=lambda x: str(x["sample_id"]))
        is_fault = int(items[0]["is_fault"])
        fault_type = str(items[0].get("fault_type", "fault" if is_fault else "normal"))
        # 若个别片段电芯数不一致，按最小 N 对齐，避免 np.stack 报错。
        min_n = min(int(it["n_cells"]) for it in items)
        cell_stack = np.stack([it["cell_score_used"][:min_n] for it in items], axis=0)
        raw_stack = np.stack([it["cell_score_raw"][:min_n] for it in items], axis=0)
        idx = select_segment_indices(cell_stack, method)
        if len(idx) == 0:
            idx = np.arange(len(items))
        cluster_cell_score = cell_stack[idx].mean(axis=0)
        cluster_cell_score_raw = raw_stack[idx].mean(axis=0)
        pack_scores = np.asarray([it["pack_score"] for it in items], dtype=float)
        pack_score = float(pack_scores[idx].mean())
        cell_top_score = segment_risk_from_cell_score(cluster_cell_score_raw, None)
        cluster_score = 0.5 * pack_score + 0.5 * cell_top_score
        y_cell = items[0]["y_cell"][:min_n]
        true_idx = np.where(y_cell > 0)[0]
        order = np.argsort(-cluster_cell_score)
        ranks = []
        for fi in true_idx:
            pos = np.where(order == fi)[0]
            if len(pos):
                ranks.append(int(pos[0]) + 1)
        best_rank = int(min(ranks)) if ranks else None
        mrr = float(1.0 / best_rank) if best_rank is not None else 0.0
        rows.append({
            "cluster_uid": cid,
            "vin_norm": str(items[0]["vin_norm"]),
            "is_fault": is_fault,
            "fault_type": fault_type,
            "n_segments": len(items),
            "n_used_segments": len(idx),
            "n_cells": min_n,
            "cluster_score": cluster_score,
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
            "cell_scores": cluster_cell_score,
        })
    return rows


def calibrate_threshold(calib_records, method=CLUSTER_AGG_METHOD, q=THRESHOLD_QUANTILE):
    rows = aggregate_records_to_clusters(calib_records, method)
    scores = [float(r["cluster_score"]) for r in rows if int(r["is_fault"]) == 0]
    if not scores:
        return 0.5
    return float(np.quantile(scores, q))


def compute_cluster_metrics(rows, threshold):
    y_true = np.asarray([int(r["is_fault"]) for r in rows], dtype=int)
    scores = np.asarray([float(r["cluster_score"]) for r in rows], dtype=float)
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
        "det_precision": float(p),
        "det_recall": float(rec),
        "det_f1": float(f1),
        "det_far": float(far),
        "det_auroc": safe_auc(y_true, scores),
        "det_auprc": safe_auprc(y_true, scores),
        "cond_top1": float(np.mean(cond_top1)) if cond_top1 else 0.0,
        "cond_top3": float(np.mean(cond_top3)) if cond_top3 else 0.0,
        "cond_top5": float(np.mean(cond_top5)) if cond_top5 else 0.0,
        "cond_mrr": float(np.mean(cond_mrr)) if cond_mrr else 0.0,
        "e2e_top1": float(np.mean(e2e_top1)) if e2e_top1 else 0.0,
        "e2e_top3": float(np.mean(e2e_top3)) if e2e_top3 else 0.0,
        "e2e_top5": float(np.mean(e2e_top5)) if e2e_top5 else 0.0,
        "e2e_mrr": float(np.mean(e2e_mrr)) if e2e_mrr else 0.0,
        "n_clusters": int(len(rows)),
        "n_fault_clusters": int(y_true.sum()),
        "n_normal_clusters": int((y_true == 0).sum()),
        "n_flagged_clusters": int(y_pred.sum()),
    }
    return metrics, y_pred


def compute_metrics_by_fault_type(rows, y_pred, threshold):
    out = []
    # 对每种 fault_type，仅计算该类型故障 + 所有正常簇的二分类指标。
    fault_types = sorted({str(r["fault_type"]) for r in rows if int(r["is_fault"]) == 1})
    for ft in fault_types:
        sub = [r for r in rows if int(r["is_fault"]) == 0 or str(r["fault_type"]) == ft]
        if not sub:
            continue
        m, _ = compute_cluster_metrics(sub, threshold)
        m["fault_type_eval"] = ft
        out.append(m)
    return out


def make_prediction_rows(cluster_rows, y_pred, threshold, extra):
    pred_rows = []
    for pred, r in zip(y_pred, cluster_rows):
        base = dict(extra)
        base.update({
            "cluster_uid": r["cluster_uid"],
            "vin_norm": r["vin_norm"],
            "is_fault": r["is_fault"],
            "fault_type": r["fault_type"],
            "cluster_score": r["cluster_score"],
            "threshold": threshold,
            "pred": int(pred),
            "n_segments": r["n_segments"],
            "n_used_segments": r["n_used_segments"],
            "n_cells": r["n_cells"],
            "true_fault_cells": r["true_fault_cells"],
            "top1_cell": r["top1_cell"],
            "top3_cells": r["top3_cells"],
            "top5_cells": r["top5_cells"],
            "top10_cells": r["top10_cells"],
            "best_rank": r["best_rank"],
            "mrr": r["mrr"],
        })
        topn = min(SAVE_TOP_N_CELLS, len(r["cell_scores"]))
        order = r["order"][:topn]
        for rank, idx in enumerate(order, start=1):
            base[f"rank{rank}_cell"] = int(idx + 1)
            base[f"rank{rank}_score"] = float(r["cell_scores"][idx])
        pred_rows.append(base)
    return pred_rows


# =============================================================================
# 8. Single run
# =============================================================================

def run_one(accessor, train_meta, calib_meta, test_meta, split_info, exp_cfg, out_dir):
    if DEVICE == "cuda" and CLEAR_CUDA_CACHE_EACH_RUN:
        torch.cuda.empty_cache()
    k_shot = int(split_info["k_shot"])
    repeat_id = int(split_info["repeat_id"])
    combo_id = str(split_info["combo_id"])
    run_seed = int(split_info["run_seed"]) + ESS_SEED_OFFSET
    set_seed(run_seed)
    source_cfg = SOURCE_MODELS[exp_cfg["source_key"]]
    lambda_cd = float(exp_cfg["lambda_target_cd_proto"])
    use_cd = bool(exp_cfg["use_target_cd_proto"])
    run_name = f"{exp_cfg['experiment_name']}__{combo_id}"

    print("\n" + "=" * 120)
    print("[RUN]", run_name)
    print("source:", exp_cfg["source_key"], "| target_cd_proto:", use_cd, "| lambda_cd:", lambda_cd)
    print("train segments:", len(train_meta), "calib:", len(calib_meta), "test:", len(test_meta))
    print("support fault clusters:", split_info["support_fault_clusters"])
    print("test fault clusters:", len(split_info["test_fault_clusters"]))
    print("=" * 120)

    train_loader = DataLoader(ESSFullChargeDataset(accessor, train_meta), batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)
    calib_loader = DataLoader(ESSFullChargeDataset(accessor, calib_meta), batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)
    test_loader = DataLoader(ESSFullChargeDataset(accessor, test_meta), batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_variable_cells)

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
        do_eval = (epoch == 1) or (epoch % EVAL_EVERY_EPOCH == 0) or (epoch == EPOCHS)
        if do_eval:
            calib_records = collect_records(model, calib_loader, tag=f"{run_name}_calib_e{epoch}")
            threshold = calibrate_threshold(calib_records, CLUSTER_AGG_METHOD, THRESHOLD_QUANTILE)
        else:
            threshold = float("nan")
            print(f"[SKIP CALIB INFERENCE] epoch={epoch}, EVAL_EVERY_EPOCH={EVAL_EVERY_EPOCH}", flush=True)
        score = -float(train_parts.get("loss", 0.0))
        train_log.append({"run_name": run_name, "epoch": epoch, "threshold": threshold, "earlystop_score": score, **train_parts})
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
    threshold = calibrate_threshold(calib_records, CLUSTER_AGG_METHOD, THRESHOLD_QUANTILE)
    test_rows = aggregate_records_to_clusters(test_records, CLUSTER_AGG_METHOD)
    metrics, y_pred = compute_cluster_metrics(test_rows, threshold)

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
        "repeat_id": repeat_id,
        "combo_id": combo_id,
        "best_epoch": best_epoch,
        "threshold": threshold,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "cluster_agg_method": CLUSTER_AGG_METHOD,
        **metrics,
    }
    print(
        f"\n[FINAL TEST] {run_name} | AUROC={metrics['det_auroc']:.4f} | AUPRC={metrics['det_auprc']:.4f} | "
        f"recall={metrics['det_recall']:.4f} | FAR={metrics['det_far']:.4f} | F1={metrics['det_f1']:.4f} | "
        f"Top1={metrics['e2e_top1']:.4f} | Top5={metrics['e2e_top5']:.4f} | n={metrics['n_clusters']}"
    )

    extra = {k: metric_row[k] for k in ["run_name", "experiment_name", "source_key", "lambda_source_proto", "use_target_cd_proto", "lambda_target_cd_proto", "target_cd_weighting", "k_shot", "repeat_id", "combo_id"]}
    pred_rows = make_prediction_rows(test_rows, y_pred, threshold, extra)
    bytype_rows = []
    for m in compute_metrics_by_fault_type(test_rows, y_pred, threshold):
        row = dict(extra)
        row.update(m)
        bytype_rows.append(row)

    split_row = {
        "run_name": run_name,
        "experiment_name": exp_cfg["experiment_name"],
        "source_key": exp_cfg["source_key"],
        "use_target_cd_proto": int(use_cd),
        "target_cd_weighting": TARGET_CD_WEIGHTING_NAME if use_cd else "none",
        "k_shot": k_shot,
        "repeat_id": repeat_id,
        "combo_id": combo_id,
        "run_seed": run_seed,
        **{k: ";".join(map(str, v)) if isinstance(v, list) else v for k, v in split_info.items()},
    }
    run_dir = Path(out_dir) / "per_run" / exp_cfg["experiment_name"] / combo_id
    ensure_dir(run_dir)
    pd.DataFrame(train_log).to_csv(run_dir / f"{run_name}_train_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pred_rows).to_csv(run_dir / f"{run_name}_cluster_predictions.csv", index=False, encoding="utf-8-sig")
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
            "repeat_id": repeat_id,
            "combo_id": combo_id,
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
        torch.save({"model_state": model.state_dict(), "metric": metric_row, "split": split_info}, run_dir / f"{run_name}_finetuned.pt")
    if DEVICE == "cuda" and CLEAR_CUDA_CACHE_EACH_RUN:
        del model, optimizer, best_state
        torch.cuda.empty_cache()
    return metric_row, pred_rows, split_row, bytype_rows


# =============================================================================
# 9. Main
# =============================================================================

def summarize_and_save(out_dir, metrics, preds, splits, bytype_rows):
    out_dir = Path(out_dir)
    metrics_df = pd.DataFrame(metrics)
    preds_df = pd.DataFrame(preds)
    splits_df = pd.DataFrame(splits)
    bytype_df = pd.DataFrame(bytype_rows)
    metrics_path = out_dir / "ess_sdlike_proto_transfer_metrics_all_partial.csv"
    preds_path = out_dir / "ess_sdlike_proto_transfer_cluster_predictions_all_partial.csv"
    split_path = out_dir / "ess_sdlike_proto_transfer_split_log.csv"
    bytype_path = out_dir / "ess_sdlike_proto_transfer_by_fault_type_partial.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")
    splits_df.to_csv(split_path, index=False, encoding="utf-8-sig")
    if len(bytype_df) > 0:
        bytype_df.to_csv(bytype_path, index=False, encoding="utf-8-sig")

    if len(metrics_df) > 0:
        group_cols = ["experiment_name", "source_key", "use_target_cd_proto", "target_cd_weighting", "k_shot"]
        metric_cols = [
            "det_auroc", "det_auprc", "det_recall", "det_precision", "det_far", "det_f1",
            "cond_top1", "cond_top3", "cond_top5", "cond_mrr",
            "e2e_top1", "e2e_top3", "e2e_top5", "e2e_mrr",
        ]
        metric_cols = [c for c in metric_cols if c in metrics_df.columns]
        summary = metrics_df.groupby(group_cols)[metric_cols].agg(["mean", "std", "count"]).reset_index()
        summary.columns = ["_".join([x for x in col if x]) if isinstance(col, tuple) else col for col in summary.columns]
        summary_path = out_dir / "ess_sdlike_proto_transfer_summary_mean_std.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print("\n[SUMMARY]")
        print(summary.to_string(index=False))
        print("\nSaved:")
        print(" metrics:", metrics_path)
        print(" summary:", summary_path)
        print(" preds  :", preds_path)
        if len(bytype_df) > 0:
            print(" bytype :", bytype_path)


def main():
    global RESULT_DIR, SOURCE_MODELS, K_SHOTS, N_REPEATS, ESS_META_PATH
    global ESS_OUT_DIR, ESS_NPZ_PATH, SHARD_ROOT_OVERRIDE, SOURCE_ROOT_CANDIDATES
    args = settings("ess")
    RESULT_DIR = str(args.output)
    SOURCE_MODELS = source_models(args.checkpoint)
    SOURCE_ROOT_CANDIDATES = [str(args.checkpoint.resolve().parent)]
    K_SHOTS = [args.k] if args.k else [1, 3, 5]
    N_REPEATS = args.repeats
    ESS_OUT_DIR = str(args.data.resolve())
    ESS_META_PATH = os.path.join(ESS_OUT_DIR, "ess_qc_v1_filtered_metadata.csv")
    SHARD_ROOT_OVERRIDE = os.path.join(ESS_OUT_DIR, "ess_fullcharge_T200_C3_all_inconsistency_shards")
    ESS_NPZ_PATH = None
    set_seed(SEED)
    out_dir = ensure_dir(RESULT_DIR)
    print("=" * 120)
    print("[ESS SELF-DISCHARGE-LIKE PROTOTYPE TRANSFER]")
    print("DEVICE:", DEVICE)
    print("ESS_META_PATH:", ESS_META_PATH, "exists=", os.path.exists(ESS_META_PATH))

    print("SHARD_ROOT_OVERRIDE:", SHARD_ROOT_OVERRIDE)
    print("RESULT_DIR:", RESULT_DIR)
    print("K_SHOTS:", K_SHOTS, "N_REPEATS:", N_REPEATS)
    print(
        "TARGET_CD_WEIGHTING:",
        TARGET_CD_WEIGHTING_NAME,
        "| gamma=",
        RELIABILITY_WEIGHT_GAMMA,
        "| clamp=",
        (RELIABILITY_WEIGHT_MIN, RELIABILITY_WEIGHT_MAX),
    )
    print("EXPERIMENTS:")
    print(json.dumps(EXPERIMENTS, ensure_ascii=False, indent=2))
    print("=" * 120)
    if not os.path.exists(ESS_META_PATH):
        raise FileNotFoundError(ESS_META_PATH)

    for key, cfg in SOURCE_MODELS.items():
        resolved_ckpt = resolve_source_checkpoint(cfg)
        print(f"[SOURCE CHECK] {key}: {resolved_ckpt} exists={os.path.exists(resolved_ckpt)}")
        cfg["checkpoint_resolved"] = resolved_ckpt
        if key in {exp["source_key"] for exp in EXPERIMENTS} and not os.path.exists(resolved_ckpt):
            raise FileNotFoundError(resolved_ckpt)

    meta = pd.read_csv(ESS_META_PATH)
    meta = infer_ess_domain(meta)
    print("\n[ESS SUMMARY]")
    print("normal segments:", int((meta["is_fault"] == 0).sum()), "normal clusters:", meta[meta["is_fault"] == 0]["cluster_uid"].nunique())
    print("fault segments :", int((meta["is_fault"] == 1).sum()), "fault clusters :", meta[meta["is_fault"] == 1]["cluster_uid"].nunique())
    print("fault types:")
    print(meta.groupby(["is_fault", "fault_type_for_eval"])["cluster_uid"].nunique().to_string())

    accessor = ESSPathCacheAccessor(ESS_NPZ_PATH, ESS_OUT_DIR, shard_root_override=SHARD_ROOT_OVERRIDE)
    # 先读取一个样本，尽早发现 shard_root 路径问题，避免进入训练后才报错。
    print("\n[FIRST SAMPLE PATH TEST]")
    X0, y0, m0 = accessor.get(meta.iloc[0])
    print("X0 shape:", X0.shape, "dtype:", X0.dtype, "y_sum:", int(np.asarray(y0).sum()) if y0 is not None else 0)
    normal_meta = meta[meta["is_fault"] == 0].copy()
    fault_meta = meta[meta["is_fault"] == 1].copy()

    partial_metrics_path = Path(out_dir) / "ess_sdlike_proto_transfer_metrics_all_partial.csv"
    partial_preds_path = Path(out_dir) / "ess_sdlike_proto_transfer_cluster_predictions_all_partial.csv"
    split_path = Path(out_dir) / "ess_sdlike_proto_transfer_split_log.csv"
    bytype_path = Path(out_dir) / "ess_sdlike_proto_transfer_by_fault_type_partial.csv"

    if partial_metrics_path.exists():
        old_metrics_df = pd.read_csv(partial_metrics_path)
        if "run_name" in old_metrics_df.columns:
            old_metrics_df = old_metrics_df.drop_duplicates(subset=["run_name"], keep="first")
        all_metrics = old_metrics_df.to_dict("records")
        completed = set(old_metrics_df["run_name"].astype(str).tolist())
        print(f"[RESUME] loaded existing metrics: {len(all_metrics)} rows")
    else:
        all_metrics = []
        completed = set()
    all_preds = pd.read_csv(partial_preds_path).to_dict("records") if partial_preds_path.exists() else []
    all_splits = pd.read_csv(split_path).to_dict("records") if split_path.exists() else []
    all_bytype = pd.read_csv(bytype_path).to_dict("records") if bytype_path.exists() else []

    split_jobs = []
    for k in K_SHOTS:
        for rep in range(N_REPEATS):
            if DEBUG_MAX_RUNS is not None and len(split_jobs) >= int(DEBUG_MAX_RUNS):
                break
            train_meta, calib_meta, test_meta, info = make_fewshot_split(normal_meta, fault_meta, k, rep)
            info["k_shot"] = int(k)
            info["repeat_id"] = int(rep)
            split_jobs.append((train_meta, calib_meta, test_meta, info))
        if DEBUG_MAX_RUNS is not None and len(split_jobs) >= int(DEBUG_MAX_RUNS):
            break
    print("\n[SPLIT JOBS]", len(split_jobs))
    for _, _, _, info in split_jobs[:20]:
        print(info["combo_id"], "support_fault=", len(info["support_fault_clusters"]), "test_fault=", len(info["test_fault_clusters"]), "train_seg=", info["n_train_segments"], "test_seg=", info["n_test_segments"])

    for train_meta, calib_meta, test_meta, info in split_jobs:
        for exp_cfg in EXPERIMENTS:
            run_name = f"{exp_cfg['experiment_name']}__{info['combo_id']}"
            if run_name in completed:
                print("[SKIP COMPLETED]", run_name)
                continue
            metric_row, pred_rows, split_row, bytype_rows = run_one(accessor, train_meta, calib_meta, test_meta, info, exp_cfg, out_dir)
            all_metrics.append(metric_row)
            all_preds.extend(pred_rows)
            all_splits.append(split_row)
            all_bytype.extend(bytype_rows)
            completed.add(run_name)
            summarize_and_save(out_dir, all_metrics, all_preds, all_splits, all_bytype)

    summarize_and_save(out_dir, all_metrics, all_preds, all_splits, all_bytype)
    print("\n[DONE]")


if __name__ == "__main__":
    main()
