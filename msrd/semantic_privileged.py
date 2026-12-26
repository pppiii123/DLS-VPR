"""Training-only privileged semantic-region supervision.

The image-only FoL descriptor never consumes these masks.  SAM 3
regions are used only to construct auxiliary region and relation losses during
training; the whole module is skipped in test mode.
"""

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels):
    for groups in (32, 16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class SemanticPrivilegedRegionPool(nn.Module):
    """Pool trainable visual patch descriptors inside fixed teacher masks."""

    def __init__(self, in_channels, region_dim=128, hidden_dim=256):
        super().__init__()
        if min(in_channels, region_dim, hidden_dim) <= 0:
            raise ValueError("privileged region dimensions must be positive")
        self.region_dim = int(region_dim)
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GroupNorm(_group_count(hidden_dim), hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, self.region_dim, kernel_size=1),
        )

    def forward(
        self,
        patch_features,
        region_masks,
        region_valid_mask,
        region_qualities,
        region_ids,
    ):
        if patch_features.dim() != 4:
            raise ValueError("patch_features must be [B, C, H, W]")
        if region_masks.dim() != 4:
            raise ValueError("region_masks must be [B, R, H, W]")
        batch_size, region_count = region_masks.shape[:2]
        if batch_size != patch_features.size(0):
            raise ValueError("patch features and region masks must share batch size")
        expected = (batch_size, region_count)
        for name, value in (
            ("region_valid_mask", region_valid_mask),
            ("region_qualities", region_qualities),
            ("region_ids", region_ids),
        ):
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")

        masks = F.interpolate(
            region_masks.float(),
            size=patch_features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        masses = masks.sum(dim=(-2, -1))
        qualities = region_qualities.to(
            device=patch_features.device, dtype=patch_features.dtype
        ).clamp(0.0, 1.0)
        valid = (
            region_valid_mask.to(device=patch_features.device).bool()
            & (masses > 1e-6)
            & (qualities > 0)
            & (region_ids.to(device=patch_features.device) >= 0)
        )

        projected = self.project(patch_features)
        descriptors = torch.einsum("bdhw,brhw->brd", projected, masks)
        descriptors = descriptors / masses.clamp_min(1e-6).unsqueeze(-1)
        descriptors = F.normalize(descriptors, p=2, dim=-1)
        descriptors = torch.where(valid.unsqueeze(-1), descriptors, torch.zeros_like(descriptors))
        qualities = torch.where(valid, qualities, torch.zeros_like(qualities))
        return {
            "privileged_region_descriptors": descriptors,
            "privileged_region_valid_mask": valid,
            "privileged_region_qualities": qualities,
            "privileged_region_ids": region_ids.to(device=patch_features.device, dtype=torch.long),
            "privileged_region_mass": masses.detach(),
            # Explicit FoL-mined negatives need no teacher mask: compare an
            # anchor region with the most similar projected patch in N01/N02.
            "privileged_patch_descriptors": F.normalize(projected, p=2, dim=1),
        }


def _empty_loss(reference, **stats):
    zero = reference.sum() * 0.0
    output = {"loss": zero}
    output.update({key: zero.detach() + float(value) for key, value in stats.items()})
    return output


def privileged_region_ranking_loss(
    descriptors,
    valid_mask,
    qualities,
    region_ids,
    labels,
    margin=0.10,
    patch_descriptors=None,
    hard_negative_place_ids=None,
):
    """Rank temporal landmark positives above explicit negative-place patches.

    When FoL-mined negative IDs and projected patch descriptors are available,
    each anchor uses the most similar patch from N01/N02.  The legacy
    different-place region negative remains a fallback for graph edges that
    cannot be kept inside the current batch.
    """
    if descriptors.dim() != 3:
        raise ValueError("region descriptors must be [B, R, D]")
    if margin < 0:
        raise ValueError("region ranking margin must be non-negative")
    batch_size, region_count, dimension = descriptors.shape
    expected = (batch_size, region_count)
    if any(value.shape != expected for value in (valid_mask, qualities, region_ids)):
        raise ValueError("region metadata must align with descriptors")
    if labels.shape != (batch_size,):
        raise ValueError("labels must have shape [B]")

    flat = F.normalize(descriptors.reshape(-1, dimension).float(), dim=1)
    flat_valid = valid_mask.reshape(-1).bool()
    flat_quality = qualities.reshape(-1).float().clamp(0.0, 1.0)
    flat_ids = region_ids.reshape(-1).long()
    flat_labels = labels[:, None].expand(-1, region_count).reshape(-1)
    image_ids = torch.arange(batch_size, device=descriptors.device)
    image_ids = image_ids[:, None].expand(-1, region_count).reshape(-1)

    similarity = flat @ flat.t()
    pair_valid = flat_valid[:, None] & flat_valid[None, :]
    positives = (
        pair_valid
        & (flat_labels[:, None] == flat_labels[None, :])
        & (flat_ids[:, None] == flat_ids[None, :])
        & (flat_ids[:, None] >= 0)
        & (image_ids[:, None] != image_ids[None, :])
    )
    negatives = pair_valid & (flat_labels[:, None] != flat_labels[None, :])
    has_positive = positives.any(dim=1)
    has_batch_negative = negatives.any(dim=1)

    batch_negative_values = similarity.masked_fill(~negatives, float("-inf")).max(dim=1).values
    explicit_negative_values = torch.full_like(batch_negative_values, float("-inf"))
    has_explicit_negative = torch.zeros_like(flat_valid)
    if patch_descriptors is not None or hard_negative_place_ids is not None:
        if patch_descriptors is None or hard_negative_place_ids is None:
            raise ValueError(
                "patch_descriptors and hard_negative_place_ids must be provided together"
            )
        if patch_descriptors.dim() != 4:
            raise ValueError("patch_descriptors must be [B,D,H,W]")
        if patch_descriptors.size(0) != batch_size or patch_descriptors.size(1) != dimension:
            raise ValueError("patch descriptors must align with region descriptors")
        if hard_negative_place_ids.dim() != 2 or hard_negative_place_ids.size(0) != batch_size:
            raise ValueError("hard_negative_place_ids must be [B,K]")
        patches = F.normalize(patch_descriptors.float().flatten(2).transpose(1, 2), dim=-1)
        negative_ids = hard_negative_place_ids.to(device=labels.device).long()
        candidate_indices = torch.nonzero(flat_valid & has_positive, as_tuple=False).flatten()
        for flat_index in candidate_indices.tolist():
            source_image = int(image_ids[flat_index].item())
            requested_ids = negative_ids[source_image]
            requested_ids = requested_ids[requested_ids >= 0]
            if requested_ids.numel() == 0:
                continue
            negative_images = (labels[:, None] == requested_ids[None, :]).any(dim=1)
            if not bool(negative_images.any()):
                continue
            scores = torch.einsum("d,npd->np", flat[flat_index], patches[negative_images])
            explicit_negative_values[flat_index] = scores.max()
            has_explicit_negative[flat_index] = True

    hard_negative_values = torch.where(
        has_explicit_negative,
        explicit_negative_values,
        batch_negative_values,
    )
    has_negative = has_explicit_negative | has_batch_negative
    anchors = flat_valid & has_positive & has_negative & torch.isfinite(hard_negative_values)
    if not bool(anchors.any()):
        return _empty_loss(
            descriptors,
            valid_anchors=0,
            explicit_negative_anchors=0,
            fallback_negative_anchors=0,
            hard_positive_similarity=0,
            hard_negative_similarity=0,
        )

    hard_positive_values, hard_positive_indices = similarity.masked_fill(
        ~positives, float("inf")
    ).min(dim=1)
    anchor_weights = torch.sqrt(flat_quality * flat_quality[hard_positive_indices].clamp(0.0, 1.0))
    anchor_positive_values = hard_positive_values[anchors]
    anchor_negative_values = hard_negative_values[anchors]
    per_anchor = F.relu(float(margin) - anchor_positive_values + anchor_negative_values)
    weights = anchor_weights[anchors]
    loss = (per_anchor * weights).sum() / weights.sum().clamp_min(1e-6)
    return {
        "loss": loss,
        "valid_anchors": anchors.sum().detach(),
        "explicit_negative_anchors": (anchors & has_explicit_negative).sum().detach(),
        "fallback_negative_anchors": (anchors & ~has_explicit_negative).sum().detach(),
        "hard_positive_similarity": hard_positive_values[anchors].mean().detach(),
        "hard_negative_similarity": hard_negative_values[anchors].mean().detach(),
    }


def privileged_relation_distillation_loss(
    global_descriptors,
    region_descriptors,
    region_valid_mask,
    region_qualities,
    region_ids,
    labels,
    margin=0.10,
    min_teacher_margin=0.05,
    min_teacher_advantage=0.05,
    patch_descriptors=None,
    hard_negative_place_ids=None,
):
    """Teach the image-only descriptor only relations supported by regions.

    Region similarities select a positive and a hard negative.  The selection
    and confidence gate are detached, so this loss updates the ordinary FoL
    descriptor rather than making the region branch chase its own target.
    """
    if global_descriptors.dim() != 2 or region_descriptors.dim() != 3:
        raise ValueError("global and region descriptors have invalid shapes")
    if margin < 0 or min_teacher_margin < 0 or min_teacher_advantage < 0:
        raise ValueError("relation margins must be non-negative")
    batch_size, region_count, _ = region_descriptors.shape
    if global_descriptors.size(0) != batch_size or labels.shape != (batch_size,):
        raise ValueError("global descriptors, regions and labels must align")

    regions = F.normalize(region_descriptors.float(), dim=-1)
    region_similarity = torch.einsum("brd,csd->bcrs", regions, regions)
    pair_valid = region_valid_mask[:, None, :, None] & region_valid_mask[None, :, None, :]
    same_place = labels[:, None] == labels[None, :]
    same_region = (region_ids[:, None, :, None] == region_ids[None, :, None, :]) & (
        region_ids[:, None, :, None] >= 0
    )
    allowed_regions = pair_valid & ((~same_place[:, :, None, None]) | same_region)
    teacher_pair_scores = (
        region_similarity.masked_fill(~allowed_regions, float("-inf")).amax(dim=(-2, -1)).detach()
    )

    identity = torch.eye(batch_size, device=labels.device, dtype=torch.bool)
    positive_pairs = same_place & ~identity & torch.isfinite(teacher_pair_scores)
    negative_pairs = ~same_place & torch.isfinite(teacher_pair_scores)
    has_positive = positive_pairs.any(dim=1)
    has_batch_negative = negative_pairs.any(dim=1)

    teacher_positive, positive_indices = teacher_pair_scores.masked_fill(
        ~positive_pairs, float("-inf")
    ).max(dim=1)
    batch_teacher_negative, batch_negative_indices = teacher_pair_scores.masked_fill(
        ~negative_pairs, float("-inf")
    ).max(dim=1)
    explicit_teacher_negative = torch.full_like(batch_teacher_negative, float("-inf"))
    explicit_negative_indices = torch.zeros_like(batch_negative_indices)
    has_explicit_negative = torch.zeros(batch_size, dtype=torch.bool, device=labels.device)
    if patch_descriptors is not None or hard_negative_place_ids is not None:
        if patch_descriptors is None or hard_negative_place_ids is None:
            raise ValueError(
                "patch_descriptors and hard_negative_place_ids must be provided together"
            )
        if patch_descriptors.dim() != 4:
            raise ValueError("patch_descriptors must be [B,D,H,W]")
        if patch_descriptors.size(0) != batch_size or patch_descriptors.size(
            1
        ) != region_descriptors.size(-1):
            raise ValueError("patch descriptors must align with region descriptors")
        if hard_negative_place_ids.dim() != 2 or hard_negative_place_ids.size(0) != batch_size:
            raise ValueError("hard_negative_place_ids must be [B,K]")
        patches = F.normalize(patch_descriptors.float().flatten(2).transpose(1, 2), dim=-1)
        negative_ids = hard_negative_place_ids.to(device=labels.device).long()
        for anchor_index in range(batch_size):
            if not bool(region_valid_mask[anchor_index].any()):
                continue
            requested_ids = negative_ids[anchor_index]
            requested_ids = requested_ids[requested_ids >= 0]
            if requested_ids.numel() == 0:
                continue
            negative_images = (labels[:, None] == requested_ids[None, :]).any(dim=1)
            if not bool(negative_images.any()):
                continue
            negative_image_indices = torch.nonzero(negative_images, as_tuple=False).flatten()
            anchor_regions = regions[anchor_index][region_valid_mask[anchor_index]]
            scores = torch.einsum("rd,npd->nrp", anchor_regions, patches[negative_images])
            per_image_scores = scores.amax(dim=(-2, -1))
            best_position = per_image_scores.argmax()
            explicit_teacher_negative[anchor_index] = per_image_scores[best_position].detach()
            explicit_negative_indices[anchor_index] = negative_image_indices[best_position]
            has_explicit_negative[anchor_index] = True

    teacher_negative = torch.where(
        has_explicit_negative,
        explicit_teacher_negative,
        batch_teacher_negative,
    )
    negative_indices = torch.where(
        has_explicit_negative,
        explicit_negative_indices,
        batch_negative_indices,
    )
    has_negative = has_explicit_negative | has_batch_negative
    teacher_margins = teacher_positive - teacher_negative
    candidate_anchors = (
        has_positive
        & has_negative
        & torch.isfinite(teacher_margins)
        & (teacher_margins >= float(min_teacher_margin))
    )
    if not bool(candidate_anchors.any()):
        return _empty_loss(
            global_descriptors,
            valid_anchors=0,
            explicit_negative_anchors=0,
            fallback_negative_anchors=0,
            teacher_margin=0,
            student_margin=0,
        )

    globals_normalized = F.normalize(global_descriptors.float(), dim=1)
    global_similarity = globals_normalized @ globals_normalized.t()
    row_indices = torch.arange(batch_size, device=global_descriptors.device)
    student_positive = global_similarity[row_indices, positive_indices]
    student_negative = global_similarity[row_indices, negative_indices]
    student_margins = student_positive - student_negative
    anchors = (
        candidate_anchors
        & torch.isfinite(student_margins)
        & (teacher_margins >= student_margins.detach() + float(min_teacher_advantage))
    )
    if not bool(anchors.any()):
        return _empty_loss(
            global_descriptors,
            valid_anchors=0,
            explicit_negative_anchors=0,
            fallback_negative_anchors=0,
            teacher_margin=0,
            student_margin=0,
        )

    image_quality = region_qualities.float().amax(dim=1).clamp(0.0, 1.0)
    anchor_teacher_margins = teacher_margins[anchors]
    anchor_student_margins = student_margins[anchors]
    weights = image_quality[anchors] * anchor_teacher_margins.clamp(min=0.0, max=1.0)
    per_anchor = F.relu(float(margin) - anchor_student_margins)
    loss = (per_anchor * weights).sum() / weights.sum().clamp_min(1e-6)
    return {
        "loss": loss,
        "valid_anchors": anchors.sum().detach(),
        "explicit_negative_anchors": (anchors & has_explicit_negative).sum().detach(),
        "fallback_negative_anchors": (anchors & ~has_explicit_negative).sum().detach(),
        "teacher_margin": teacher_margins[anchors].mean().detach(),
        "student_margin": student_margins[anchors].mean().detach(),
    }
