"""Original common blocks. The two full model forward passes stay in the domain scripts."""
import torch
import torch.nn as nn
import torch.nn.functional as F

LSTM_LAYERS = 1

class AttentionPooling1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, max(dim // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(dim // 2, 1), 1),
        )

    def forward(self, x):
        w = self.attn(x).squeeze(-1)
        w = torch.softmax(w, dim=1)
        return torch.sum(x * w.unsqueeze(-1), dim=1)


class MaskedAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, max(dim // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(dim // 2, 1), 1),
        )

    def forward(self, H, valid_mask):
        score = self.attn(H).squeeze(-1)
        score = score.masked_fill(~valid_mask, -1e9)
        weight = torch.softmax(score, dim=1)
        weight = weight * valid_mask.float()
        weight = weight / torch.clamp(weight.sum(dim=1, keepdim=True), min=1e-12)
        pooled = torch.sum(H * weight.unsqueeze(-1), dim=1)
        return pooled, weight


class CellTemporalEncoder(nn.Module):
    def __init__(self, in_channels=3, cnn_hidden=64, lstm_hidden=64, d_model=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(32, cnn_hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_hidden,
            hidden_size=lstm_hidden,
            num_layers=LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if LSTM_LAYERS == 1 else 0.1,
        )
        self.temporal_pool = AttentionPooling1D(lstm_hidden * 2)
        self.proj = nn.Sequential(
            nn.Linear(lstm_hidden * 2, d_model),
            nn.ReLU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        feat = self.cnn(x)
        feat = feat.transpose(1, 2)
        out, _ = self.lstm(feat)
        emb = self.temporal_pool(out)
        return self.proj(emb)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)

def mwpa_losses(outputs, batch, source_prototypes, *, pos_weight, temperature,
                gamma, weight_min, weight_max):
    """Shared cell BCE and prototype CE on the same labeled support cells.

    Normal packs contribute labeled normal cells. Faulty packs contribute
    annotated positives only. The rank term uses its own, unchanged mask.
    """
    h = outputs["H_sd_norm"]
    logits = outputs["cell_logits"]
    y = batch["y_cell"]
    pack = batch["y_pack"].reshape(-1, 1)
    known = batch["valid_mask"].bool() & batch["y_cell_mask"].bool() & (y >= 0)
    selected = known & (((pack == 0) & (y == 0)) | ((pack == 1) & (y > 0)))
    x = logits[selected]
    if x.numel() == 0:
        return x.sum(), h[selected].sum(), {
            "cd_weight_mean": 0.0, "cd_weight_min": 0.0,
            "cd_weight_max": 0.0, "cd_weighted_cells": 0.0,
        }

    labels = (y[selected] > 0).long()
    source = F.normalize(source_prototypes.detach().to(h), dim=-1)
    similarity = h[selected] @ source.T
    # Only the weights are detached. The target embeddings receive both gradients.
    with torch.no_grad():
        margin = (similarity[:, 1] - similarity[:, 0]) * (2 * labels - 1)
        weights = (2.0 * torch.sigmoid(gamma * margin)).clamp(weight_min, weight_max)

    # Retain the original positive-class correction inside each cell's BCE.
    bce = F.binary_cross_entropy_with_logits(
        x, labels.to(x), pos_weight=pos_weight, reduction="none"
    )
    ce = F.cross_entropy(similarity / temperature, labels, reduction="none")
    # Both means divide by the selected cell count, not the sum of weights.
    cell_loss = (weights * bce).mean()
    proto_loss = (weights * ce).mean()
    mean, low, high = torch.stack((weights.mean(), weights.min(), weights.max())).tolist()
    return cell_loss, proto_loss, {
        "cd_weight_mean": mean, "cd_weight_min": low,
        "cd_weight_max": high, "cd_weighted_cells": float(weights.numel()),
    }
