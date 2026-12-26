# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
# -*- coding: UTF-8 -*-
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.distances import CosineSimilarity, DotProductSimilarity
import torch
import torch.nn.functional as F
from collections import defaultdict


loss_fn = losses.MultiSimilarityLoss(alpha=1.0, beta=50, base=0.0, distance=DotProductSimilarity())
miner = miners.MultiSimilarityMiner(epsilon=0.1, distance=CosineSimilarity())
BatchHardMiner = miners.BatchHardMiner()


def build_global_loss(embedding_size, memory_size):
    """Build optional cross-batch mining without retaining any computation graph."""
    if memory_size <= 0:
        return None
    return losses.CrossBatchMemory(
        loss=loss_fn,
        embedding_size=embedding_size,
        memory_size=memory_size,
        miner=miner,
    )


def loss_function(descriptors, labels, cross_batch_loss=None):
    if cross_batch_loss is not None:
        return cross_batch_loss(descriptors, labels)
    return loss_fn(descriptors, labels, miner(descriptors, labels))


def index_to_coords(index, grid_size):
    grid_h, grid_w = grid_size
    row = index // grid_w
    col = index % grid_w
    return row, col


def get_patch_center_mapping(index, local_features, grid_size):
    """Map a DINO patch index to a local-decoder feature using a 3x3 mean."""
    grid_h, grid_w = grid_size
    patch_i, patch_j = index_to_coords(index, grid_size)
    local_h, local_w = local_features.shape[:2]

    # This generalizes the original 322 -> 89 coordinate mapping while
    # preserving its patch-center convention for the 23x23 baseline grid.
    new_i = int(round((float(patch_i) + 0.5) * local_h / grid_h))
    new_j = int(round((float(patch_j) + 0.5) * local_w / grid_w))
    new_i = min(max(new_i, 0), local_h - 1)
    new_j = min(max(new_j, 0), local_w - 1)

    row_start, row_end = max(new_i - 1, 0), min(new_i + 2, local_h)
    col_start, col_end = max(new_j - 1, 0), min(new_j + 2, local_w)
    return local_features[row_start:row_end, col_start:col_end, :].mean(dim=(0, 1))


def loss_function_weak_supervision(
    descriptors, weak_supervision_info, labels, masks, image_names, max_triplets_per_image=5
):
    """Learn local correspondences from patch assignments in same-place views."""
    bs = len(image_names)

    all_f = weak_supervision_info[0]  # [bs, C, H*W]
    all_p = weak_supervision_info[1]  # [bs, num_classes, H*W]
    all_grid_shapes = weak_supervision_info[2]  # [bs, 2]
    all_l = weak_supervision_info[3]

    label_to_indices = defaultdict(list)
    for i, label in enumerate(labels):
        label_to_indices[int(label)].append(i)

    total_loss = 0.0
    total_triplets = 0

    for i in range(bs):
        current_label = int(labels[i])
        group_indices = label_to_indices[current_label]

        if len(group_indices) < 2:
            continue

        cur_idx = group_indices.index(i)
        next_idx = (cur_idx + 1) % len(group_indices)
        j = group_indices[next_idx]

        f1 = all_f[i]
        p1 = all_p[i]
        l1 = all_l[i]
        grid_size1 = tuple(int(value) for value in all_grid_shapes[i].tolist())

        f2 = all_f[j]
        p2 = all_p[j]
        l2 = all_l[j]
        grid_size2 = tuple(int(value) for value in all_grid_shapes[j].tolist())

        triplet_loc = get_weak_supervision_triplets(
            f1, f2, p1, p2, masks[i].squeeze(0), max_triplets_per_image
        )

        if not triplet_loc:
            continue

        a_ids, p_ids, simps = zip(*triplet_loc)
        n_triplets = len(a_ids)

        anchors = get_patch_center_mapping_batch(a_ids, l1, grid_size1)
        positives = get_patch_center_mapping_batch(p_ids, l2, grid_size2)

        losses = triplet_cosine_loss_vectorized(anchors, positives)
        batch_loss = torch.sum(losses * torch.tensor(simps, device=losses.device)) * 1e-2

        total_loss += batch_loss
        total_triplets += n_triplets

    if total_triplets > 0:
        return total_loss / total_triplets
    return descriptors.sum() * 0.0


def get_weak_supervision_triplets(f1, f2, p1, p2, mask1, max_triplets=4):
    """Mine patch pairs and similarity scores for weak local supervision."""
    valid_mask = mask1 > 0.1
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)

    if valid_indices.numel() < 2:
        return []

    assigned_classes = torch.argmax(p1[:, valid_indices], dim=0)  # [num_valid]

    candidate_mask = p2[assigned_classes] > 0.1  # [num_valid, H*W]

    anchors = f1[:, valid_indices].t()  # [num_valid, C]

    sim_matrix = F.cosine_similarity(
        anchors.unsqueeze(1), f2.t().unsqueeze(0), dim=-1
    )  # [num_valid, H*W]

    sim_matrix_masked = sim_matrix.clone()
    sim_matrix_masked[~candidate_mask] = -10.0

    top2_vals, top2_idxs = torch.topk(sim_matrix_masked, k=2, dim=1)

    condition1 = top2_vals[:, 0] > 0.8
    # Lowe-style distinctiveness must be applied to distances, not directly
    # to positive cosine similarities.  The previous similarity ratio (> 2)
    # was practically unreachable when both candidates were in [0.8, 1.0].
    best_distance = (1.0 - top2_vals[:, 0]).clamp_min(0.0)
    second_distance = (1.0 - top2_vals[:, 1]).clamp_min(1e-6)
    condition2 = best_distance < 0.8 * second_distance
    valid_mask = condition1 & condition2

    valid_indices_filtered = valid_indices[valid_mask]
    p_ids = top2_idxs[valid_mask, 0]
    sim_vals = top2_vals[valid_mask, 0]

    triplets = [
        [a_id.item(), p_id.item(), sim_val.item()]
        for a_id, p_id, sim_val in zip(valid_indices_filtered, p_ids, sim_vals)
    ]
    return triplets[:max_triplets]


def get_patch_center_mapping_batch(indices, mapping_info, grid_size):
    if isinstance(mapping_info, torch.Tensor) and mapping_info.dim() == 2:
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=mapping_info.device)
        return mapping_info[index_tensor]

    return torch.stack([get_patch_center_mapping(i, mapping_info, grid_size) for i in indices])


def triplet_cosine_loss_vectorized(anchors, positives):
    return 1 - F.cosine_similarity(anchors, positives, dim=1)


def match_batch_tensor(fm1, fm2, trainflag, grid_size, T2=0.7):
    """Match local descriptors and average accepted pair similarities during training."""
    M = torch.matmul(fm2, fm1.T)  # (N,l,l) 100,529,529

    max1 = torch.argmax(M, dim=1)  # (N,l) 100,529
    max2 = torch.argmax(M, dim=2)  # (N,l) 100,529
    batch_indices = torch.arange(M.shape[0], device=M.device).reshape((-1, 1))
    m = max2[batch_indices, max1]
    valid = torch.arange(M.shape[-1], device=M.device).repeat((M.shape[0], 1)) == m

    scores = torch.zeros(fm2.shape[0], device=fm2.device)

    for i in range(fm2.shape[0]):  # fm2.shape[0]:2
        idx1 = torch.nonzero(valid[i, :], as_tuple=True)[0]
        idx2 = max1[i, :][idx1]  # 832
        assert idx1.shape == idx2.shape

        if idx1.numel() > 0:
            # Calculate cosine similarity and apply threshold
            cos_similarity = torch.sum(fm1[idx1] * fm2[i][idx2], dim=1)
            valid_pairs = cos_similarity > T2
            idx1 = idx1[valid_pairs]
            idx2 = idx2[valid_pairs]

        if trainflag:
            if idx1.numel() > 0:
                similarity = torch.mean(torch.sum(fm1[idx1] * fm2[i][idx2], dim=1), dim=0)
            else:
                # No trustworthy local correspondence: skip this pair while
                # preserving a differentiable, finite zero on the right device.
                similarity = (fm1.sum() + fm2[i].sum()) * 0.0
            return similarity

        else:
            scores[i] = idx1.numel()
    return scores  # 100,


# code from https://github.com/Lu-Feng/SelaVPR
def local_sim(features_1, features_2, trainflag=False):
    # B, H, W, C = features_2.shape
    B, Num, C = features_2.shape
    if trainflag:
        queries = features_1
        preds = features_2
        similarity = torch.zeros(B, device=features_2.device)
        for i in range(B):
            query, pred = queries[i], preds[i].unsqueeze(0)
            similarity[i] = match_batch_tensor(query, pred, trainflag, grid_size=(61, 61))
        return similarity
    else:
        query = features_1  # 61,61,128
        preds = features_2  # 100,61,61,128
        scores = match_batch_tensor(query, preds, trainflag, grid_size=(61, 61))
        return scores


# code from https://github.com/Lu-Feng/SelaVPR
def calculate(local_features, triplets):
    total_loss = 0.0

    for anchor_idx, positive_idx, negative_idx in zip(triplets[0], triplets[1], triplets[2]):
        anchor = local_features[anchor_idx].unsqueeze(0)
        positive = local_features[positive_idx].unsqueeze(0)
        negative = local_features[negative_idx].unsqueeze(0)

        simP = local_sim(anchor, positive, trainflag=True)
        simN = local_sim(anchor, negative, trainflag=True)
        loss = torch.sum(torch.clamp(-simP + simN + 0.0, min=0.0))
        total_loss += loss

    return total_loss


def loss_function_local(descriptors, local_f, labels):
    miner_outputs = BatchHardMiner(descriptors, labels)
    loss_local = calculate(local_f, miner_outputs)
    return loss_local


def weighted_cosine_similarity_loss(fg1, fg2, bg1, bg2, fg_weight=0.7):
    fg_similarity = F.cosine_similarity(fg1.unsqueeze(0), fg2.unsqueeze(0))
    bg_similarity = F.cosine_similarity(bg1.unsqueeze(0), bg2.unsqueeze(0))
    loss = fg_weight * (1 - fg_similarity) + (1 - fg_weight) * (1 - bg_similarity)
    return loss.mean()


def compute_foreground_background_features(local_feature, mask):
    foreground = local_feature * mask.unsqueeze(-1)
    background = local_feature * (1 - mask).unsqueeze(-1)
    summed_foreground = torch.sum(foreground, dim=(0, 1))
    summed_background = torch.sum(background, dim=(0, 1))
    return summed_foreground, summed_background


def loss_sep(seps, labels):
    bs = len(labels)
    total_loss = 0.0

    from collections import defaultdict
    import random

    grouped_indices = defaultdict(list)
    for i in range(bs):
        grouped_indices[int(labels[i])].append(i)

    for i in range(bs):
        current_label = int(labels[i])
        possible_indices = [
            sample_idx for sample_idx in grouped_indices[current_label] if sample_idx != i
        ]
        if not possible_indices:
            continue
        selected_idx = random.choice(possible_indices)

        local_feature_current = seps[0][i]
        mask_current = seps[1][i]
        local_feature_selected = seps[0][selected_idx]
        mask_selected = seps[1][selected_idx]
        fg_current, bg_current = compute_foreground_background_features(
            local_feature_current, mask_current
        )
        fg_selected, bg_selected = compute_foreground_background_features(
            local_feature_selected, mask_selected
        )
        fg_current = F.normalize(fg_current, p=2, dim=-1)
        bg_current = F.normalize(bg_current, p=2, dim=-1)
        fg_selected = F.normalize(fg_selected, p=2, dim=-1)
        bg_selected = F.normalize(bg_selected, p=2, dim=-1)

        loss = weighted_cosine_similarity_loss(fg_current, fg_selected, bg_current, bg_selected)
        total_loss += loss / bs

    return total_loss
