# -*- coding: UTF-8 -*-
import math
import os
import hashlib
from typing import Dict, List, Optional, Tuple

import torch


class SemanticTeacherCache:
    """Read offline landmark masks, quality scores and hard-negative place IDs."""

    def __init__(self, cache_path: str, min_quality: float = 0.10) -> None:
        if not cache_path:
            raise ValueError("semantic_cache_path must be set")
        if not 0.0 <= min_quality <= 1.0:
            raise ValueError("min_quality must lie in [0, 1]")

        self.cache_path = cache_path
        self.min_quality = float(min_quality)
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        self.meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        self.items = payload.get("items", payload) if isinstance(payload, dict) else payload
        if not isinstance(self.items, dict):
            raise ValueError("Semantic cache must be a dict or contain an 'items' dict")

        cache_size = self.meta.get("cache_size")
        if cache_size is None:
            self.mask_shape = self._infer_mask_shape()
        elif isinstance(cache_size, (list, tuple)) and len(cache_size) == 2:
            self.mask_shape = (int(cache_size[0]), int(cache_size[1]))
        else:
            raise ValueError("cache meta.cache_size must be [height, width]")
        if self.mask_shape[0] <= 0 or self.mask_shape[1] <= 0:
            raise ValueError(f"Invalid semantic cache mask shape: {self.mask_shape}")

        self.last_missing_count = 0
        self.last_invalid_count = 0
        self.last_valid_count = 0
        self.last_inferred_quality_count = 0
        self.last_quality_rejected_count = 0
        self.record_field_stats = self._summarize_record_fields()
        self.has_independent_regions = any(
            isinstance(record, dict) and isinstance(record.get("regions"), list)
            for record in self.items.values()
        )

    def _summarize_record_fields(self) -> Dict[str, int]:
        """Inspect cheap schema fields without scanning every cached mask."""
        stats = {
            "total_records": len(self.items),
            "non_dict_records": 0,
            "missing_quality": 0,
            "explicit_invalid": 0,
            "missing_mask": 0,
            "independent_region_records": 0,
        }
        for record in self.items.values():
            if not isinstance(record, dict):
                stats["non_dict_records"] += 1
                continue
            if "quality" not in record or record.get("quality") is None:
                stats["missing_quality"] += 1
            if not bool(record.get("valid", True)):
                stats["explicit_invalid"] += 1
            regions = record.get("regions")
            if isinstance(regions, list):
                stats["independent_region_records"] += 1
            if record.get("mask") is None and not regions:
                stats["missing_mask"] += 1
        return stats

    def _infer_mask_shape(self) -> Tuple[int, int]:
        for record in self.items.values():
            if not isinstance(record, dict):
                continue
            raw_mask = record.get("mask")
            if raw_mask is None and isinstance(record.get("regions"), list):
                raw_mask = next(
                    (
                        region.get("mask")
                        for region in record["regions"]
                        if isinstance(region, dict) and region.get("mask") is not None
                    ),
                    None,
                )
            if raw_mask is None:
                continue
            mask = torch.as_tensor(raw_mask)
            if mask.dim() == 3 and mask.size(0) == 1:
                mask = mask.squeeze(0)
            if mask.dim() == 2:
                return int(mask.size(0)), int(mask.size(1))
        raise ValueError("Cannot infer mask shape from an empty semantic cache")

    def __len__(self) -> int:
        return len(self.items)

    def hard_negative_place_map(self) -> Dict[int, List[int]]:
        """Return one consistent FoL-mined hard-negative list per place."""
        mapping: Dict[int, List[int]] = {}
        for image_name, record in self.items.items():
            if not isinstance(record, dict) or record.get("place_id") is None:
                continue
            place_id = int(record["place_id"])
            raw_ids = record.get("hard_negative_place_ids", [])
            if raw_ids is None:
                raw_ids = []
            if not isinstance(raw_ids, (list, tuple)):
                raise ValueError(f"hard_negative_place_ids for {image_name} must be a list")
            negative_ids = []
            for value in raw_ids:
                negative_id = int(value)
                if negative_id != place_id and negative_id not in negative_ids:
                    negative_ids.append(negative_id)
            previous = mapping.get(place_id)
            if previous is not None and previous != negative_ids:
                raise ValueError(
                    f"Inconsistent hard negatives for place {place_id}: "
                    f"{previous} versus {negative_ids}"
                )
            mapping[place_id] = negative_ids
        return mapping

    def _lookup(self, image_name: str) -> Tuple[Optional[Dict], bool]:
        key = str(image_name)
        if key in self.items:
            return self.items[key], False
        basename = os.path.basename(key)
        if basename in self.items:
            return self.items[basename], False
        return None, True

    def _read_mask(self, record: Dict, image_name: str) -> torch.Tensor:
        raw_mask = record.get("mask")
        if raw_mask is None and isinstance(record.get("regions"), list):
            aggregate = torch.zeros(self.mask_shape, dtype=torch.float32)
            for index, region in enumerate(record["regions"]):
                if not isinstance(region, dict) or region.get("mask") is None:
                    continue
                region_mask = self._coerce_mask(region["mask"], f"{image_name}.regions[{index}]")
                quality, _ = self._read_quality(region, region_mask)
                aggregate = torch.maximum(aggregate, region_mask * quality)
            return aggregate
        if raw_mask is None:
            return torch.zeros(self.mask_shape, dtype=torch.float32)
        return self._coerce_mask(raw_mask, image_name)

    def _coerce_mask(self, raw_mask, image_name: str) -> torch.Tensor:
        mask = torch.as_tensor(raw_mask, dtype=torch.float32)
        if mask.dim() == 3 and mask.size(0) == 1:
            mask = mask.squeeze(0)
        if mask.dim() != 2 or tuple(mask.shape) != self.mask_shape:
            raise ValueError(
                f"Cached mask for {image_name} must have shape {self.mask_shape}, "
                f"got {tuple(mask.shape)}"
            )
        if not torch.isfinite(mask).all():
            raise ValueError(f"Cached mask for {image_name} contains NaN or Inf")
        return mask.clamp(min=0.0, max=1.0)

    @staticmethod
    def _stable_region_id(region_key: str) -> int:
        digest = hashlib.sha256(region_key.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def _read_regions(self, record: Dict, image_name: str) -> List[Dict]:
        raw_regions = record.get("regions")
        if raw_regions is None:
            return []
        if not isinstance(raw_regions, list):
            raise ValueError(f"Cached regions for {image_name} must be a list")
        output = []
        for index, region in enumerate(raw_regions):
            if not isinstance(region, dict):
                raise ValueError(f"Cached region {index} for {image_name} must be a dict")
            if region.get("mask") is None:
                continue
            mask = self._coerce_mask(region["mask"], f"{image_name}.regions[{index}]")
            quality, inferred = self._read_quality(region, mask)
            landmark_id = str(region.get("landmark_id", "")).strip()
            place_id = region.get("place_id", record.get("place_id"))
            region_key = str(region.get("region_key", "")).strip()
            if not region_key:
                if place_id is None or not landmark_id:
                    raise ValueError(
                        f"Region {index} for {image_name} needs region_key or "
                        "place_id + landmark_id"
                    )
                region_key = f"{place_id}:{landmark_id}"
            valid = (
                bool(region.get("valid", True))
                and bool(mask.max() > 0)
                and quality >= self.min_quality
            )
            output.append(
                {
                    "mask": mask,
                    "quality": quality,
                    "valid": valid,
                    "region_id": self._stable_region_id(region_key),
                    "quality_inferred": inferred,
                }
            )
        return output

    @staticmethod
    def _read_quality(record: Dict, mask: torch.Tensor) -> Tuple[float, bool]:
        """Read V2 quality or infer it from the weighted mask for legacy caches."""
        raw_quality = record.get("quality")
        inferred = raw_quality is None
        if inferred:
            # Legacy aggregate masks are already confidence weighted. Their
            # peak is therefore a compatible per-image quality estimate;
            # binary legacy masks naturally receive quality 1.
            quality = float(mask.max().item())
        else:
            try:
                quality = float(raw_quality)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid semantic cache quality value: {raw_quality!r}"
                ) from error
            if not math.isfinite(quality):
                raise ValueError(f"Semantic cache quality must be finite, got {quality}")
        return min(max(quality, 0.0), 1.0), inferred

    def audit(self, max_samples: int = 2048) -> Dict[str, float]:
        """Estimate usable teacher coverage before starting a long training run."""
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        total_records = len(self.items)
        stride = max(total_records // max_samples, 1)
        sampled = effective_valid = inferred_quality = 0
        explicit_invalid = empty_masks = quality_rejected = 0
        quality_sum = 0.0
        for record_index, (image_name, record) in enumerate(self.items.items()):
            if record_index % stride != 0:
                continue
            if not isinstance(record, dict):
                continue
            mask = self._read_mask(record, image_name)
            quality, was_inferred = self._read_quality(record, mask)
            mask_nonempty = bool(mask.max() > 0)
            record_valid = bool(record.get("valid", True))
            is_valid = record_valid and mask_nonempty and quality >= self.min_quality

            sampled += 1
            inferred_quality += int(was_inferred)
            explicit_invalid += int(not record_valid)
            empty_masks += int(not mask_nonempty)
            quality_rejected += int(record_valid and mask_nonempty and quality < self.min_quality)
            effective_valid += int(is_valid)
            quality_sum += quality
            if sampled >= max_samples:
                break

        return {
            **self.record_field_stats,
            "sampled_records": sampled,
            "sampled_effective_valid": effective_valid,
            "sampled_explicit_invalid": explicit_invalid,
            "sampled_empty_masks": empty_masks,
            "sampled_inferred_quality": inferred_quality,
            "sampled_quality_rejected": quality_rejected,
            "sampled_quality_mean": quality_sum / max(sampled, 1),
            "sampled_valid_ratio": effective_valid / max(sampled, 1),
        }

    def _box_union(self, record: Dict) -> torch.Tensor:
        union = torch.zeros(self.mask_shape, dtype=torch.float32)
        source_size = record.get("source_size")
        if not isinstance(source_size, (list, tuple)) or len(source_size) != 2:
            return union
        source_height, source_width = float(source_size[0]), float(source_size[1])
        if source_height <= 0 or source_width <= 0:
            return union

        cache_height, cache_width = self.mask_shape
        for annotation in record.get("annotations", []):
            if not isinstance(annotation, dict):
                continue
            try:
                box = [float(value) for value in annotation.get("box_xyxy", [])]
            except (TypeError, ValueError):
                continue
            if len(box) != 4 or not all(math.isfinite(value) for value in box):
                continue
            x1, y1, x2, y2 = box
            left = max(0, min(cache_width, int(x1 / source_width * cache_width)))
            top = max(0, min(cache_height, int(y1 / source_height * cache_height)))
            right = max(0, min(cache_width, math.ceil(x2 / source_width * cache_width)))
            bottom = max(0, min(cache_height, math.ceil(y2 / source_height * cache_height)))
            if right > left and bottom > top:
                union[top:bottom, left:right] = 1.0
        return union

    def get_batch(
        self,
        image_names: List[str],
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = len(image_names)
        masks = torch.zeros(batch_size, 1, *self.mask_shape, dtype=torch.float32)
        box_unions = torch.zeros_like(masks)
        valid_mask = torch.zeros(batch_size, dtype=torch.bool)
        qualities = torch.zeros(batch_size, dtype=torch.float32)
        region_entries: List[List[Dict]] = [[] for _ in image_names]
        hard_negative_entries: List[List[int]] = [[] for _ in image_names]

        missing_count = 0
        invalid_count = 0
        valid_count = 0
        inferred_quality_count = 0
        quality_rejected_count = 0
        for image_index, image_name in enumerate(image_names):
            record, missing = self._lookup(image_name)
            if missing:
                missing_count += 1
                invalid_count += 1
                continue
            if not isinstance(record, dict):
                raise ValueError(f"Semantic cache record for {image_name} must be a dict")

            place_id = record.get("place_id")
            raw_negative_ids = record.get("hard_negative_place_ids", [])
            if raw_negative_ids is None:
                raw_negative_ids = []
            if not isinstance(raw_negative_ids, (list, tuple)):
                raise ValueError(f"hard_negative_place_ids for {image_name} must be a list")
            hard_negative_entries[image_index] = [
                int(value)
                for value in raw_negative_ids
                if place_id is None or int(value) != int(place_id)
            ]

            mask = self._read_mask(record, image_name)
            quality, quality_was_inferred = self._read_quality(record, mask)
            regions = self._read_regions(record, image_name)
            region_entries[image_index] = regions
            mask_nonempty = bool(mask.max() > 0)
            record_valid = bool(record.get("valid", True))
            is_valid = record_valid and quality >= self.min_quality and mask_nonempty
            masks[image_index, 0] = mask
            box_union = self._box_union(record)
            if not bool(box_union.any()):
                box_union = (mask > 0).to(dtype=torch.float32)
            box_unions[image_index, 0] = box_union
            qualities[image_index] = quality
            valid_mask[image_index] = is_valid
            inferred_quality_count += int(quality_was_inferred)
            quality_rejected_count += int(
                record_valid and mask_nonempty and quality < self.min_quality
            )
            inferred_quality_count += sum(int(region["quality_inferred"]) for region in regions)
            if is_valid:
                valid_count += 1
            else:
                invalid_count += 1

        self.last_missing_count = missing_count
        self.last_invalid_count = invalid_count
        self.last_valid_count = valid_count
        self.last_inferred_quality_count = inferred_quality_count
        self.last_quality_rejected_count = quality_rejected_count

        max_regions = max((len(regions) for regions in region_entries), default=0)
        # Keep a stable rank-4 tensor even for an all-empty batch.
        max_regions = max(max_regions, 1)
        region_masks = torch.zeros(batch_size, max_regions, *self.mask_shape, dtype=torch.float32)
        region_valid_mask = torch.zeros(batch_size, max_regions, dtype=torch.bool)
        region_qualities = torch.zeros(batch_size, max_regions, dtype=torch.float32)
        region_ids = torch.full((batch_size, max_regions), -1, dtype=torch.long)
        for image_index, regions in enumerate(region_entries):
            for region_index, region in enumerate(regions[:max_regions]):
                region_masks[image_index, region_index] = region["mask"]
                region_valid_mask[image_index, region_index] = region["valid"]
                region_qualities[image_index, region_index] = region["quality"]
                region_ids[image_index, region_index] = region["region_id"]

        max_hard_negatives = max((len(values) for values in hard_negative_entries), default=0)
        max_hard_negatives = max(max_hard_negatives, 1)
        hard_negative_place_ids = torch.full((batch_size, max_hard_negatives), -1, dtype=torch.long)
        for image_index, negative_ids in enumerate(hard_negative_entries):
            if negative_ids:
                hard_negative_place_ids[image_index, : len(negative_ids)] = torch.tensor(
                    negative_ids, dtype=torch.long
                )

        batch = {
            "aggregate_masks": masks,
            "box_union_masks": box_unions,
            "valid_mask": valid_mask,
            "qualities": qualities,
            "region_masks": region_masks,
            "region_valid_mask": region_valid_mask,
            "region_qualities": region_qualities,
            "region_ids": region_ids,
            "hard_negative_place_ids": hard_negative_place_ids,
        }
        if device is not None:
            batch = {key: value.to(device) for key, value in batch.items()}
        return batch
