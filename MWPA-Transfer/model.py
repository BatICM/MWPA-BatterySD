"""CH initialization and MWPA target adaptation, Eqs. (11)-(28)."""

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CNN_HIDDEN = LSTM_HIDDEN = 64
LSTM_LAYERS = TRANSFORMER_LAYERS = 1
TRANSFORMER_HEADS = 4
TRANSFORMER_DROPOUT = 0.1
Q = 0.02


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
        self.cell_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=TRANSFORMER_LAYERS, enable_nested_tensor=False
        )
        self.proj_sd = ProjectionHead(d_model, d_proto)
        self.prototypes = nn.Parameter(torch.randn(2, d_proto) * 0.02)
        nn.init.xavier_uniform_(self.prototypes)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.pack_pool = MaskedAttentionPool(d_proto)
        self.pack_head = nn.Sequential(
            nn.Linear(d_proto + 5, d_proto),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_proto, 1),
        )

    @torch.no_grad()
    def encode(self, x, valid):
        """Frozen backbone. Each row represents one [T,N,3] segment."""
        b, t, n, c = x.shape
        cells = x.transpose(1, 2).reshape(-1, t, c)
        emb = torch.cat([self.cell_encoder(chunk) for chunk in cells.split(512)])
        return self.cell_transformer(emb.view(b, n, -1), src_key_padding_mask=~valid)

    def forward(self, features, valid):
        h = F.normalize(self.proj_sd(features), dim=-1)
        sim = h @ F.normalize(self.prototypes, dim=-1).T
        # logit_scale stores beta after importing the linear CH scale.
        logits = self.logit_scale.exp() * (sim[..., 1] - sim[..., 0])
        a = logits.sigmoid().masked_fill(~valid, 0)
        n = valid.sum(1)
        mean = a.sum(1) / n
        var = ((a - mean[:, None]).square() * valid).sum(1) / n
        ordered = a.masked_fill(~valid, -1).sort(1, descending=True).values
        top = ordered[:, 0]
        k = torch.minimum(n, (n * Q).ceil().long().clamp(3, 20))
        top_mean = ordered.cumsum(1).gather(1, (k - 1)[:, None]).flatten() / k
        median = ordered.gather(1, (n // 2)[:, None]).flatten()
        stats = torch.stack([mean, var.clamp_min(1e-12).sqrt(), top, top_mean, top - median], 1)
        pooled, _ = self.pack_pool(h, valid)
        pack = self.pack_head(torch.cat([pooled, stats], 1)).flatten()
        return h, logits, a, pack


def load_ch(path, device):
    """Load the CH state dictionary or the original CH checkpoint with NumPy prototypes."""
    # The legacy checkpoint also contains float32 NumPy summaries.
    with torch.serialization.safe_globals(
        [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("float32"))]
    ):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint).copy()
    if not (0 < state["logit_scale"].item() < math.inf):
        raise ValueError("Expected a positive linear logit scale in the CH checkpoint")
    state["logit_scale"] = state["logit_scale"].log()
    model = SelfDischargePrototypeModel()
    model.load_state_dict(state, strict=True)
    model.cell_encoder.requires_grad_(False)
    model.cell_transformer.requires_grad_(False)
    return model.to(device).eval()


def objective(outputs, source, pack_y, cell_y, valid, labeled):
    """Eqs. (19)-(27). Empty auxiliary losses contribute zero."""
    h, logits, a, pack = outputs
    fault = pack_y.bool()
    known = valid & labeled
    pos = known & cell_y.bool()
    neg = known & ~cell_y.bool()
    selected = known & (~fault[:, None] | pos)

    # Eq. (23): the margin is positive when the source agrees with the label.
    sim = h @ F.normalize(source.detach(), dim=-1).T
    rho = (sim[..., 1] - sim[..., 0]) * (2 * cell_y.float() - 1)
    weights = (2 * torch.sigmoid(2.0 * rho.detach())).clamp(0.25, 2.0)
    factor = selected * weights / selected.sum().clamp_min(1)
    cell = (
        factor * F.binary_cross_entropy_with_logits(logits, cell_y.float(), reduction="none")
    ).sum()
    # Two-class cross entropy at tau=0.15, retaining gradients into h.
    mw = (factor * F.softplus(-rho / 0.15)).sum()

    # Eq. (21): all valid positive-negative pairs per eligible segment.
    pairs = pos[:, :, None] & neg[:, None, :]
    hinge = F.relu(0.5 - a[:, :, None] + a[:, None, :])
    counts = pairs.sum((1, 2))
    ranking = ((hinge * pairs).sum((1, 2)) / counts.clamp_min(1)).sum()
    ranking = ranking / (counts > 0).sum().clamp_min(1)
    normal = (F.relu(pack.sigmoid() - 0.10) * ~fault).sum() / (~fault).sum().clamp_min(1)
    pack_loss = F.binary_cross_entropy_with_logits(pack, pack_y.float())
    return pack_loss + cell + 0.3 * ranking + 0.2 * normal + 0.05 * mw
