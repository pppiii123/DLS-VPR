# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
# -*- coding: UTF-8 -*-
import torch
from os.path import join
import shutil
import logging


def load_model_checkpoint(
    checkpoint_path,
    model,
    device="cpu",
    strict=True,
    allowed_missing_prefixes=(),
    allowed_unexpected_prefixes=(),
):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" in checkpoint:
        model_state_dict = checkpoint["model_state_dict"]
    else:
        model_state_dict = checkpoint

    model_state_dict = {
        key[len("module.") :] if key.startswith("module.") else key: value
        for key, value in model_state_dict.items()
    }
    model_keys = set(model.state_dict())
    # Some released FoL checkpoints retain an unused dust-bin parameter. Both
    # this FoL implementation and the supplied reference use 1-mask instead;
    # discard only this exact legacy key when the target does not define it.
    legacy_dust_bin = "aggregator.dust_bin"
    if legacy_dust_bin in model_state_dict and legacy_dust_bin not in model_keys:
        del model_state_dict[legacy_dust_bin]
        logging.info(
            "Ignoring unused legacy FoL checkpoint key: %s. "
            "All other checkpoint parameters remain subject to mismatch checks.",
            legacy_dust_bin,
        )

    if strict and not allowed_missing_prefixes and not allowed_unexpected_prefixes:
        model.load_state_dict(model_state_dict, strict=True)
    else:
        incompatible = model.load_state_dict(model_state_dict, strict=False)
        unexpected = [
            key
            for key in incompatible.unexpected_keys
            if not any(key.startswith(prefix) for prefix in allowed_unexpected_prefixes)
        ]
        disallowed_missing = [
            key
            for key in incompatible.missing_keys
            if not any(key.startswith(prefix) for prefix in allowed_missing_prefixes)
        ]
        if unexpected or disallowed_missing:
            raise RuntimeError(
                "Checkpoint/model mismatch. "
                f"Missing keys: {disallowed_missing}; unexpected keys: {unexpected}"
            )
    return checkpoint


def save_checkpoint(args, state, is_best, filename, recalls_rerank=None):
    if recalls_rerank is None:
        model_path = join(args.save_dir, filename)
    else:
        model_path = join(
            args.save_dir, f"MNN_R1_{recalls_rerank[0]:.2f}_R5_{recalls_rerank[1]:.2f}_{filename}"
        )
    torch.save(state, model_path)
    if is_best:
        shutil.copyfile(model_path, join(args.save_dir, "best_R5_model.pth"))
