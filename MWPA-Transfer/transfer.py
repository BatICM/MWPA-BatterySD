"""Shared training, calibration and evaluation for the two main transfer tasks."""

import argparse
import copy
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from model import Q, load_ch, objective


@torch.no_grad()
def encode(model, stream, domain, device):
    # Only frozen features are shared between splits. Each entry retains the
    # original cell order. Source inputs in both datasets have fixed width.
    groups, physical, labels = defaultdict(list), {}, {}
    features, cells, masks, pending = [], [], [], []
    width = 220 if domain == "qas" else 416

    def flush():
        x = torch.as_tensor(np.stack(pending), dtype=torch.float32, device=device)
        valid = torch.ones(len(x), width, dtype=torch.bool, device=device)
        features.append(model.encode(x, valid).cpu())
        pending.clear()

    for unit, identity, fault, x, y, mask in stream:
        if x.shape != (200, width, 3) or not np.isfinite(x).all():
            raise ValueError(f"Invalid input segment for {unit}")
        if y.shape != (width,) or mask.shape != y.shape or bool((y & mask).any()) != bool(fault):
            raise ValueError(f"Inconsistent cell annotations for {unit}")
        if (
            physical.setdefault(unit, identity) != identity
            or labels.setdefault(unit, fault) != fault
        ):
            raise ValueError(f"Inconsistent unit identifier or label for {unit}")
        if groups[unit] and not np.array_equal(cells[groups[unit][0]], y):
            raise ValueError(f"Cell annotations vary within {unit}")
        groups[unit].append(len(cells))
        cells.append(y)
        masks.append(mask)
        pending.append(x)
        if len(pending) == 8:
            flush()
        if len(cells) % 500 == 0:
            print(f"Encoded {len(cells)} segments", flush=True)
    if pending:
        flush()
    normal = sorted(u for u in groups if labels[u] == 0)
    fault = sorted(u for u in groups if labels[u] == 1)
    expected = (333, 5) if domain == "qas" else (13, 29)
    if (len(normal), len(fault)) != expected:
        raise ValueError(f"Expected {expected} normal and faulty units")
    print(f"{len(cells)} segments, {len(normal)} normal and {len(fault)} faulty units", flush=True)
    return (
        torch.cat(features),
        torch.from_numpy(np.stack(cells)),
        torch.from_numpy(np.stack(masks)),
        dict(groups),
        physical,
        normal,
        fault,
    )


def split(domain, normal, fault, identity, k, seed, repeat):
    """Partition physical devices before constructing any segment batches."""
    rng = np.random.default_rng(seed + 1000 * k + repeat)
    support = sorted(rng.choice(fault, k, replace=False).tolist())
    query = sorted(set(fault) - set(support))
    if domain == "qas":
        pool = np.random.default_rng(seed).permutation(normal).tolist()
        train, cal, test = pool[:200], pool[200:267], pool[267:]
    else:
        # Some state-specific cluster IDs refer to the same physical stack/cluster.
        # Place both states in one partition, maintaining 3/5/5 normal clusters.
        support_ids = {identity[u] for u in support}
        query_ids = {identity[u] for u in query}
        train = [u for u in normal if identity[u] in support_ids]
        test = [u for u in normal if identity[u] in query_ids]
        pool = sorted(set(normal) - set(train) - set(test))
        rng.shuffle(pool)
        if len(test) > 5 or len(train) > 3:
            raise ValueError("Cannot isolate physical cluster IDs in this split")
        n = 5 - len(test)
        test.extend(pool[:n])
        cal = pool[n : n + 5]
        train.extend(pool[n + 5 :])
    partitions = [train + support, cal, test + query]
    ids = [{identity[u] for u in part} for part in partitions]
    if ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2]:
        raise ValueError("Physical identity crosses adaptation, calibration or test sets")
    return train, support, cal, test, query


def training_indices(domain, groups, train, support, seed):
    # QAS normal cap of 300 with at least one segment from each of 200 units.
    normal = [i for u in train for i in groups[u]]
    if domain == "qas" and len(normal) > 300:
        first = [groups[u][0] for u in train]
        extra = sorted(set(normal) - set(first))
        normal = (
            first
            + np.random.default_rng(seed).choice(extra, 300 - len(first), replace=False).tolist()
        )
    return normal + [i for u in support for i in groups[u]]


def adapt(initial, arrays, indices, epochs, batch_size, seed):
    torch.manual_seed(seed)
    model = copy.deepcopy(initial).train()
    model.cell_encoder.eval()
    model.cell_transformer.eval()
    source = initial.prototypes.detach().clone()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    device = source.device
    idx = torch.tensor(indices, device=device)
    x, y, mask = (t.index_select(0, idx) for t in arrays)
    valid = torch.ones_like(y)
    pack_y = (y & mask).any(1)
    for epoch in range(epochs):
        for b in torch.randperm(len(idx), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x[b], valid[b])
            loss = objective(outputs, source, pack_y[b], y[b], valid[b], mask[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
    return model.eval()


def aggregate(raw, head):
    """Eqs. (29)-(32). Raw scores determine risk, robust z-scores rank cells."""
    m, n = raw.shape
    k = min(n, 20, max(3, math.ceil(Q * n)))
    strongest = np.sort(raw, axis=1)[:, -k:].mean(1)
    keep = np.argsort(-strongest, kind="stable")[: math.ceil(m / 5)]
    chosen = raw[keep]
    risk = 0.5 * head[keep].mean() + 0.5 * np.sort(chosen.mean(0))[-k:].mean()
    centered = chosen - np.median(chosen, axis=1, keepdims=True)
    mad = np.median(np.abs(centered), axis=1, keepdims=True)
    z = centered / (1.4826 * mad + 1e-6)
    return float(risk), np.argsort(-z.mean(0), kind="stable")[:5]


@torch.no_grad()
def predict(model, features, groups, units, fault, domain):
    indices, ends = [], []
    for unit in units:
        cap = 8 if domain == "qas" and unit in fault else 10
        indices.extend(groups[unit][:cap])
        ends.append(len(indices))
    chunks = []
    for b in torch.tensor(indices, device=features.device).split(64):
        x = features[b]
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        _, _, scores, head = model(x, valid)
        chunks.append(torch.cat([scores, head.sigmoid()[:, None]], 1))
    scores = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite evaluation scores")
    return {
        u: aggregate(scores[i:j, :-1], scores[i:j, -1]) for u, i, j in zip(units, [0] + ends, ends)
    }


def evaluate(predictions, cal, test, query, truth):
    # Eqs. (33)-(34). Only normal calibration devices influence delta.
    delta = float(np.quantile([predictions[u][0] for u in cal], 0.95))
    risks = np.array([predictions[u][0] for u in test + query])
    labels = np.array([0] * len(test) + [1] * len(query))
    detected = risks >= delta
    recall = [truth[u][predictions[u][1]].sum() / truth[u].sum() for u in query]
    hit = detected[len(test) :] & (np.array(recall) > 0)
    return dict(
        threshold=delta,
        AUROC=roc_auc_score(labels, risks),
        AUPRC=average_precision_score(labels, risks),
        F1=f1_score(labels, detected),
        Top5=hit.mean(),
        Recall5_macro=np.mean(recall),
    )


def experiment(domain, initial, data, args):
    x, y, mask, groups, identities, normal, fault = data
    truth = {u: (y[ids[0]] & mask[ids[0]]).numpy() for u, ids in groups.items()}
    arrays = tuple(t.to(args.device) for t in (x, y, mask))
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    shots = [1, 2] if domain == "qas" else [1, 3, 5]
    for k in shots:
        for rep in range(10):
            seed = args.seed + 1000 * k + rep
            train, support, cal, test, query = split(
                domain, normal, fault, identities, k, args.seed, rep
            )
            indices = training_indices(domain, groups, train, support, seed)
            model = adapt(initial, arrays, indices, args.epochs, args.batch_size, seed)
            preds = predict(model, arrays[0], groups, cal + test + query, fault, domain)
            metrics = evaluate(preds, cal, test, query, truth)
            rows.append(
                dict(
                    domain=domain,
                    k=k,
                    repeat=rep,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    normal_adapt=len(train),
                    normal_calib=len(cal),
                    normal_test=len(test),
                    fault_test=len(query),
                    **metrics,
                )
            )
            print(
                f"{domain} k={k}, run {rep+1}/10, F1={metrics['F1']:.4f}, "
                f"Top-5={metrics['Top5']:.4f}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(args.output / f"{domain}_splits.csv", index=False)
    metrics = ["AUROC", "AUPRC", "F1", "Top5", "Recall5_macro"]
    summary = pd.DataFrame(rows).groupby("k")[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(args.output / f"{domain}_summary.csv")
    print(summary.round(4).to_string())


def run(domain, reader):
    parser = argparse.ArgumentParser(description=f"CH to {domain.upper()} MWPA transfer")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    if domain == "qas":
        parser.add_argument("--fault-dir", type=Path, dest="auxiliary")
    else:
        parser.add_argument("--array-root", type=Path, dest="auxiliary")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20 if domain == "qas" else 8)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    initial = load_ch(args.checkpoint, args.device)
    stream = reader(args.data, args.seed, args.auxiliary)
    data = encode(initial, stream, domain, args.device)
    experiment(domain, initial, data, args)
