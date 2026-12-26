"""Image retrieval and mutual nearest neighbor (MNN) re-ranking."""

import logging
import faiss
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def mnn_counts(query, candidates, threshold=0.7):
    """Count reciprocal pairs of unit descriptors above the cosine threshold."""
    similarity = candidates @ query.T
    # For each query patch, follow the best match and then match back.
    forward = similarity.argmax(dim=1)
    reverse = similarity.argmax(dim=2)
    reciprocal = reverse.gather(1, forward) == torch.arange(len(query), device=query.device)
    # Use the original pairwise dot product for the strict threshold test.
    rows, cols = reciprocal.nonzero(as_tuple=True)
    matched = candidates[rows, forward[rows, cols]]
    accepted = (matched * query[cols]).sum(-1) > threshold
    return torch.bincount(rows[accepted], minlength=len(candidates))


def rerank(predictions, local, offset, depth, device, batch_size):
    """Sort only the retrieved prefix. Ties retain the global retrieval order."""
    ranked = predictions.copy()
    for i, row in enumerate(predictions):
        ids = row[:depth]
        query = local[offset + i].to(device)
        counts = []
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            candidates = torch.nn.utils.rnn.pad_sequence(
                [local[int(j)] for j in chunk], batch_first=True
            ).to(device)
            counts.append(mnn_counts(query, candidates).cpu())
        order = np.argsort(-torch.cat(counts).numpy(), kind="stable")
        ranked[i, : len(ids)] = ids[order]
    return ranked


def loader(args, dataset):
    return DataLoader(
        dataset,
        batch_size=args.infer_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.device == "cuda",
    )


def bounded_rerank(args, dataset, model, predictions):
    """Keep local descriptors only for one group of queries and their candidates."""
    ranked = predictions.copy()
    for start in tqdm(range(0, len(predictions), args.query_batch_size), desc="MNN"):
        group = predictions[start : start + args.query_batch_size]
        offset = dataset.database_num + start
        candidates = np.unique(group[:, : args.rerank_depth]).tolist()
        indices = candidates + list(range(offset, offset + len(group)))
        local = {}
        for images, ids in loader(args, Subset(dataset, indices)):
            _, patches = model(images.to(args.device), test=True)
            local.update(zip(ids.tolist(), patches.float().cpu()))
        ranked[start : start + len(group)] = rerank(
            group, local, offset, args.rerank_depth, args.device, args.match_batch_size
        )
    return ranked


def recalls(predictions, positives, ranks):
    hits = np.asarray([np.isin(row, pos) for row, pos in zip(predictions, positives)])
    return np.array([100 * hits[:, :k].any(axis=1).mean() for k in ranks])


@torch.no_grad()
def evaluate(args, dataset, model):
    """Return recall percentages for global retrieval and optionally MNN."""
    model.eval()
    n = dataset.database_num
    if not n or not dataset.queries_num:
        raise ValueError("Evaluation requires a nonempty database and query set")
    descriptors = []
    local = {}
    for images, ids in tqdm(loader(args, dataset), desc=dataset.dataset_name):
        features, patches = model(images.to(args.device), test=True)
        descriptors.append(features.float().cpu())
        if not args.global_only and not args.efficient_ram_testing:
            local.update(zip(ids.tolist(), patches.float().cpu()))
    features = torch.cat(descriptors).numpy()
    index = faiss.IndexFlatL2(features.shape[1])
    index.add(features[:n])
    depth = 0 if args.global_only else args.rerank_depth
    _, predictions = index.search(features[n:], min(n, max(max(args.recall_values), depth)))
    positives = dataset.get_positives()
    result = {"Global": recalls(predictions, positives, args.recall_values)}
    if depth:
        if args.efficient_ram_testing:
            ranked = bounded_rerank(args, dataset, model, predictions)
        else:
            ranked = rerank(predictions, local, n, depth, args.device, args.match_batch_size)
        result["MNN"] = recalls(ranked, positives, args.recall_values)
    for stage, values in result.items():
        metrics = "  ".join(f"R@{k} {v:.2f}" for k, v in zip(args.recall_values, values))
        logging.info("%s  %s  %s", dataset.dataset_name, stage, metrics)
    return result
