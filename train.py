# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
# -*- coding: UTF-8 -*-
import sys
import math
import torch
import logging
import numpy as np
from tqdm import tqdm
import multiprocessing
from os.path import join
from datetime import datetime
from torch.utils.data.dataloader import DataLoader
from torch.cuda.amp import autocast, GradScaler
import util
from options import parse_args
import commons
import datasets
import network_FoL
from loss import (
    build_global_loss,
    loss_function,
    loss_function_local,
    loss_sep,
    loss_function_weak_supervision,
)
from dataloaders.GSVCities import get_GSVCities
from msrd import (
    HardNegativePlaceBatchSampler,
    SemanticTeacherCache,
    privileged_region_ranking_loss,
    privileged_relation_distillation_loss,
)


def flatten_batch_image_names(img_names, batch_size, images_per_place):
    image_names = []
    for place_idx in range(batch_size):
        for image_idx in range(images_per_place):
            image_names.append(str(img_names[image_idx][place_idx]))
    return image_names


def build_optimizer(model, args):
    backbone_lr = args.lr if args.backbone_lr is None else args.backbone_lr
    bare_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    backbone_ids = {id(parameter) for parameter in bare_model.backbone.parameters()}
    backbone_parameters = []
    head_parameters = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in backbone_ids:
            backbone_parameters.append(parameter)
        else:
            head_parameters.append(parameter)

    parameter_groups = []
    if head_parameters:
        parameter_groups.append({"params": head_parameters, "lr": args.lr, "name": "heads"})
    if backbone_parameters:
        parameter_groups.append(
            {"params": backbone_parameters, "lr": backbone_lr, "name": "backbone"}
        )

    if args.optim == "adam":
        optimizer = torch.optim.Adam(parameter_groups)
    elif args.optim == "sgd":
        optimizer = torch.optim.SGD(parameter_groups, momentum=0.9, weight_decay=0.001)
    elif args.optim == "adamw":
        optimizer = torch.optim.AdamW(parameter_groups, weight_decay=9.5e-9)
    else:
        raise ValueError(f"Unknown optimizer: {args.optim}")
    return optimizer


def build_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio):
    def lr_factor(step):
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / warmup_steps)
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor), lr_factor


def set_scheduler_progress(scheduler, optimizer, lr_factor, optimizer_step):
    """Place a newly-created scheduler at the right step for legacy checkpoints."""
    scheduler.last_epoch = optimizer_step
    factor = lr_factor(optimizer_step)
    current_lrs = []
    for base_lr, parameter_group in zip(scheduler.base_lrs, optimizer.param_groups):
        parameter_group["lr"] = base_lr * factor
        current_lrs.append(parameter_group["lr"])
    scheduler._last_lr = current_lrs


def hold_resumed_learning_rates(scheduler, optimizer):
    """Keep the checkpoint LRs fixed when extra epochs extend a finished run."""
    if len(scheduler.base_lrs) != len(optimizer.param_groups):
        raise ValueError("Scheduler/optimizer group counts differ on resume")
    held_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    ratios = []
    for base_lr, held_lr in zip(scheduler.base_lrs, held_lrs):
        if base_lr == 0:
            if held_lr != 0:
                raise ValueError("Cannot hold a nonzero LR with a zero scheduler base LR")
            ratios.append(0.0)
        else:
            ratios.append(held_lr / base_lr)
    scheduler.lr_lambdas = [lambda step, ratio=ratio: ratio for ratio in ratios]
    scheduler._last_lr = held_lrs
    return held_lrs


def make_checkpoint_state(
    epoch_num,
    model,
    optimizer,
    scheduler,
    scaler,
    optimizer_step,
    best_r5,
    not_improved_num,
    cross_batch_loss,
    recalls=None,
):
    state = {
        "epoch_num": epoch_num,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "optimizer_step": optimizer_step,
        "best_r5": float(best_r5),
        "not_improved_num": not_improved_num,
    }
    if cross_batch_loss is not None:
        state["cross_batch_memory_state_dict"] = cross_batch_loss.state_dict()
    if recalls is not None:
        state["recalls"] = recalls
    return state


def main():
    args = parse_args(training=True)
    if args.resume_constant_lr and args.resume is None:
        raise ValueError("--resume_constant_lr requires --resume")
    start_time = datetime.now()
    args.save_dir = join("logs", args.save_dir, start_time.strftime("%Y-%m-%d_%H-%M-%S"))
    commons.setup_logging(args.save_dir)
    commons.make_deterministic(args.seed)
    logging.info(f"Arguments: {args}")
    logging.info(f"The outputs are being saved in {args.save_dir}")
    logging.info(f"Using {torch.cuda.device_count()} GPUs and {multiprocessing.cpu_count()} CPUs")
    args.features_dim = 8448

    model = network_FoL.FoLNet(
        foundation_model=args.foundation_model,
        model_name=args.model_name,
        use_semantic_privileged_training=args.use_semantic_privileged_training,
        semantic_privileged_region_dim=args.semantic_privileged_region_dim,
        semantic_privileged_hidden_dim=args.semantic_privileged_hidden_dim,
        topk_patches=args.topk_patches,
        dino_repo_path=args.dino_repo_path,
        dino_weights_path=args.dino_weights_path,
    )
    model = model.to(args.device)

    resume_checkpoint = None
    if args.init_checkpoint is not None:
        allowed_missing_prefixes = []
        if args.use_semantic_privileged_training:
            allowed_missing_prefixes.append("semantic_privileged_branch.")
        util.load_model_checkpoint(
            args.init_checkpoint,
            model,
            device=args.device,
            strict=True,
            allowed_missing_prefixes=tuple(allowed_missing_prefixes),
        )
        logging.info(f"Initialized model weights from {args.init_checkpoint}")
    elif args.resume is not None:
        resume_checkpoint = util.load_model_checkpoint(args.resume, model, device=args.device)
        logging.info(f"Loaded training checkpoint from {args.resume}")

    if args.device == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_size_bytes = num_params * 4
    total_size_mb = total_size_bytes / 1048576
    print(f"Total number of trainable parameters: {num_params}")
    print(f"Total size of parameters: {total_size_mb:.2f} MB")

    #### Setup Optimizer and Loss
    optimizer = build_optimizer(model, args)
    logging.info(
        "Optimizer groups: "
        + ", ".join(
            f"{group.get('name', index)} lr={group['lr']:.3e}"
            for index, group in enumerate(optimizer.param_groups)
        )
    )

    best_r5 = start_epoch_num = not_improved_num = 0

    logging.info(f"Output dimension of the model is {args.features_dim}")

    semantic_cache = None
    if args.use_semantic_privileged_training:
        if not args.semantic_cache_path:
            raise ValueError("--semantic_cache_path is required for semantic training")
        semantic_cache = SemanticTeacherCache(
            args.semantic_cache_path,
            min_quality=args.semantic_min_quality,
        )
        logging.info(
            f"Loaded semantic teacher cache from {args.semantic_cache_path} "
            f"with {len(semantic_cache)} records; min_quality={args.semantic_min_quality}"
        )
        semantic_cache_audit = semantic_cache.audit()
        logging.info(
            "Semantic teacher cache audit: "
            f"total={semantic_cache_audit['total_records']}, "
            f"missing_quality={semantic_cache_audit['missing_quality']}, "
            f"explicit_invalid={semantic_cache_audit['explicit_invalid']}, "
            f"sampled={semantic_cache_audit['sampled_records']}, "
            f"sampled_valid={semantic_cache_audit['sampled_effective_valid']}, "
            f"sampled_valid_ratio={semantic_cache_audit['sampled_valid_ratio']:.2%}, "
            f"sampled_inferred_quality={semantic_cache_audit['sampled_inferred_quality']}, "
            f"sampled_quality_mean={semantic_cache_audit['sampled_quality_mean']:.4f}"
        )
        if semantic_cache_audit["sampled_effective_valid"] <= 0:
            raise RuntimeError(
                "Semantic teacher preflight found no usable records. Check cache "
                "valid flags, mask contents, inferred quality and quality threshold."
            )
        if args.use_semantic_privileged_training and not semantic_cache.has_independent_regions:
            raise ValueError(
                "--use_semantic_privileged_training requires independent per-landmark "
                "regions; legacy aggregate heatmaps are not sufficient"
            )

    #### Getting GSVCities
    train_dataset = get_GSVCities(
        args.resize,
        base_path=args.gsv_cities_path,
        subset_file=args.gsv_subset_file,
        img_per_place=args.gsv_img_per_place,
        min_img_per_place=args.gsv_min_img_per_place,
        random_sample_from_each_place=args.gsv_random_sample_from_each_place,
        photometric_augment=args.photometric_augment,
        cities=args.gsv_cities,
    )

    hard_negative_batch_sampler = None
    if args.use_explicit_hard_negative_sampling:
        hard_negative_map = semantic_cache.hard_negative_place_map()
        hard_negative_batch_sampler = HardNegativePlaceBatchSampler(
            place_ids=train_dataset.places_ids,
            hard_negative_map=hard_negative_map,
            batch_size=args.train_batch_size,
            seed=args.seed,
            drop_last=False,
        )
        if hard_negative_batch_sampler.mapped_edges <= 0:
            raise RuntimeError(
                "No cache hard-negative edges map to the training dataset. Check "
                "place-id prefixes, cache provenance and --gsv_cities_path."
            )
        logging.info(
            "Explicit hard-negative sampler: "
            f"requested_edges={hard_negative_batch_sampler.requested_edges}, "
            f"mapped_edges={hard_negative_batch_sampler.mapped_edges}, "
            f"mapped_places={hard_negative_batch_sampler.mapped_places}, "
            f"batch_places={args.train_batch_size}."
        )
        train_loader_config = {
            "batch_sampler": hard_negative_batch_sampler,
            "num_workers": args.num_workers,
            "pin_memory": True,
        }
    else:
        train_loader_config = {
            "batch_size": args.train_batch_size,
            "num_workers": args.num_workers,
            "drop_last": False,
            "pin_memory": True,
            "shuffle": False,
        }

    if args.skip_eval:
        test_ds = None
        logging.info("Skipping evaluation during training.")
    else:
        logging.debug(
            f"Loading dataset {args.eval_dataset_name} from folder {args.eval_datasets_folder}"
        )
        eval_resize_by_foundation = {
            "dinov2": [504, 504],
            "dinov3": [512, 512],
        }
        args.resize = eval_resize_by_foundation[args.foundation_model]
        test_ds = datasets.load_dataset(args, args.eval_datasets_folder, args.eval_dataset_name)
        logging.info(f"Test set: {test_ds}")

    #### Training loop
    ds = DataLoader(dataset=train_dataset, **train_loader_config)
    micro_batches_per_epoch = len(ds)
    optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / args.grad_accum_steps)
    total_optimizer_steps = max(args.epochs_num * optimizer_steps_per_epoch, 1)
    warmup_steps = round(args.warmup_epochs * optimizer_steps_per_epoch)
    scheduler, scheduler_lr_factor = build_scheduler(
        optimizer,
        total_steps=total_optimizer_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    scaler = GradScaler(enabled=args.device == "cuda")
    cross_batch_loss = build_global_loss(
        embedding_size=args.features_dim,
        memory_size=args.cross_batch_memory_size,
    )
    if cross_batch_loss is not None:
        descriptor_batch_size = args.train_batch_size * args.gsv_img_per_place
        if args.cross_batch_memory_size < descriptor_batch_size:
            raise ValueError(
                "--cross_batch_memory_size must be at least train_batch_size * "
                "gsv_img_per_place when enabled"
            )
        cross_batch_loss = cross_batch_loss.to(args.device)
        logging.info(
            f"Global CrossBatchMemory enabled with {args.cross_batch_memory_size} image descriptors."
        )

    optimizer_step = 0
    if resume_checkpoint is not None and isinstance(resume_checkpoint, dict):
        start_epoch_num = int(resume_checkpoint.get("epoch_num", -1)) + 1
        best_r5 = float(resume_checkpoint.get("best_r5", 0.0))
        not_improved_num = int(resume_checkpoint.get("not_improved_num", 0))
        optimizer_step = int(
            resume_checkpoint.get("optimizer_step", start_epoch_num * optimizer_steps_per_epoch)
        )
        optimizer_restored = False
        if "optimizer_state_dict" in resume_checkpoint:
            try:
                optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
                optimizer_restored = True
            except ValueError as error:
                logging.warning(
                    f"Could not restore optimizer state ({error}); continuing with a fresh optimizer."
                )
        if optimizer_restored and "scheduler_state_dict" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        else:
            set_scheduler_progress(
                scheduler,
                optimizer,
                scheduler_lr_factor,
                optimizer_step,
            )
        if args.resume_constant_lr:
            if not optimizer_restored or "scheduler_state_dict" not in resume_checkpoint:
                raise RuntimeError(
                    "--resume_constant_lr requires checkpoint optimizer and scheduler states"
                )
            held_lrs = hold_resumed_learning_rates(scheduler, optimizer)
            logging.info(f"Holding checkpoint learning rates for remaining epochs: {held_lrs}")
        if "scaler_state_dict" in resume_checkpoint:
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        if cross_batch_loss is not None and "cross_batch_memory_state_dict" in resume_checkpoint:
            try:
                cross_batch_loss.load_state_dict(resume_checkpoint["cross_batch_memory_state_dict"])
            except (RuntimeError, ValueError) as error:
                logging.warning(
                    f"Could not restore cross-batch memory ({error}); starting with an empty memory."
                )

    if start_epoch_num >= args.epochs_num:
        raise ValueError(
            f"Checkpoint starts at epoch {start_epoch_num}, but --epochs_num is "
            f"{args.epochs_num}; increase --epochs_num (it denotes the total)."
        )

    logging.info(
        f"Schedule: {optimizer_steps_per_epoch} optimizer steps/epoch, "
        f"{total_optimizer_steps} total, {warmup_steps} warmup; "
        f"gradient accumulation={args.grad_accum_steps}."
    )

    for epoch_num in range(start_epoch_num, args.epochs_num):
        logging.info(f"Start training epoch: {epoch_num:02d}")
        if hard_negative_batch_sampler is not None:
            hard_negative_batch_sampler.set_epoch(epoch_num)

        epoch_start_time = datetime.now()
        epoch_losses = []
        epoch_local_losses = []
        epoch_global_losses = []
        epoch_semantic_region_losses = []
        epoch_semantic_relation_losses = []
        epoch_semantic_region_anchors = []
        epoch_semantic_relation_anchors = []
        epoch_semantic_region_explicit_anchors = []
        epoch_semantic_region_fallback_anchors = []
        epoch_semantic_relation_explicit_anchors = []
        epoch_semantic_relation_fallback_anchors = []
        WS_losses = []
        model = model.train()
        if cross_batch_loss is not None:
            cross_batch_loss = cross_batch_loss.train()

        optimizer.zero_grad(set_to_none=True)  # start a fresh accumulation window

        for batch_idx, (images, place_id, img_names) in enumerate(tqdm(ds)):
            accumulation_group_start = (batch_idx // args.grad_accum_steps) * args.grad_accum_steps
            accumulation_group_size = min(
                args.grad_accum_steps,
                micro_batches_per_epoch - accumulation_group_start,
            )
            BS, N, ch, h, w = images.shape
            images = images.view(BS * N, ch, h, w)
            labels = place_id.view(-1).to(args.device)
            image_names = flatten_batch_image_names(img_names, BS, N)
            semantic_teacher_batch = None
            if semantic_cache is not None:
                semantic_teacher_batch = semantic_cache.get_batch(image_names, device=args.device)
            with autocast(enabled=args.device == "cuda"):
                outputs = model(
                    images.to(args.device),
                    semantic_teacher_batch=semantic_teacher_batch,
                )
                (
                    descriptors,
                    local_f,
                    loss_kl_1,
                    loss_kl_2,
                    seps,
                    weak_supervision_info,
                    mask_guide,
                    semantic_outputs,
                ) = outputs
                # Metric-learning arithmetic and its memory queue stay in fp32;
                # gradients still flow through the cast to the mixed-precision model.
                loss_global = loss_function(
                    descriptors.float(), labels, cross_batch_loss=cross_batch_loss
                )
                epoch_global_losses.append(loss_global.item())
                loss_local = loss_function_local(descriptors, local_f, labels)
                if not torch.is_tensor(loss_local):
                    loss_local = descriptors.new_tensor(loss_local)
                loss_separate = loss_sep(seps, labels)
                if not torch.is_tensor(loss_separate):
                    loss_separate = descriptors.new_tensor(loss_separate)
                device = loss_kl_1.device
                scale_factor = torch.tensor(5e-3, device=device, dtype=torch.float32)
                loss_kl_1 = loss_kl_1.mean()
                loss_kl_2 = loss_kl_2.mean()
                loss_weak_supervision = loss_function_weak_supervision(
                    descriptors, weak_supervision_info, labels, mask_guide, image_names
                )
                zero = descriptors.sum() * 0.0
                region_result = {
                    "loss": zero,
                    "valid_anchors": zero.detach(),
                    "explicit_negative_anchors": zero.detach(),
                    "fallback_negative_anchors": zero.detach(),
                    "hard_positive_similarity": zero.detach(),
                    "hard_negative_similarity": zero.detach(),
                }
                relation_result = {
                    "loss": zero,
                    "valid_anchors": zero.detach(),
                    "explicit_negative_anchors": zero.detach(),
                    "fallback_negative_anchors": zero.detach(),
                    "teacher_margin": zero.detach(),
                    "student_margin": zero.detach(),
                }
                if (
                    args.use_semantic_privileged_training
                    and semantic_outputs is not None
                    and "privileged_region_descriptors" in semantic_outputs
                ):
                    with autocast(enabled=False):
                        region_result = privileged_region_ranking_loss(
                            semantic_outputs["privileged_region_descriptors"].float(),
                            semantic_outputs["privileged_region_valid_mask"],
                            semantic_outputs["privileged_region_qualities"].float(),
                            semantic_outputs["privileged_region_ids"],
                            labels,
                            margin=args.semantic_region_rank_margin,
                            patch_descriptors=semantic_outputs["privileged_patch_descriptors"],
                            hard_negative_place_ids=semantic_teacher_batch[
                                "hard_negative_place_ids"
                            ],
                        )
                        relation_result = privileged_relation_distillation_loss(
                            descriptors.float(),
                            semantic_outputs["privileged_region_descriptors"].float(),
                            semantic_outputs["privileged_region_valid_mask"],
                            semantic_outputs["privileged_region_qualities"].float(),
                            semantic_outputs["privileged_region_ids"],
                            labels,
                            margin=args.semantic_relation_margin,
                            min_teacher_margin=(args.semantic_relation_min_teacher_margin),
                            min_teacher_advantage=(args.semantic_relation_min_teacher_advantage),
                            patch_descriptors=semantic_outputs["privileged_patch_descriptors"],
                            hard_negative_place_ids=semantic_teacher_batch[
                                "hard_negative_place_ids"
                            ],
                        )
                loss_semantic_region = region_result["loss"]
                loss_semantic_relation = relation_result["loss"]
                loss_components = {
                    "global": loss_global,
                    "local": loss_local,
                    "kl_1": loss_kl_1,
                    "kl_2": loss_kl_2,
                    "separate": loss_separate,
                    "weak_supervision": loss_weak_supervision,
                    "semantic_region": loss_semantic_region,
                    "semantic_relation": loss_semantic_relation,
                }
                nonfinite_losses = [
                    name
                    for name, value in loss_components.items()
                    if not bool(torch.isfinite(torch.as_tensor(value)).all())
                ]
                if nonfinite_losses:
                    raise FloatingPointError(
                        "Non-finite training loss detected in: "
                        + ", ".join(nonfinite_losses)
                        + ". Stop before corrupting model weights."
                    )
                log_message = (
                    f"loss_global: {loss_global.item()}, loss_local: {loss_local.item()}, "
                    f"loss_kl_1: {loss_kl_1.item()}, loss_kl_2: {loss_kl_2.item()}, "
                    f"loss_separate: {loss_separate.item()}, loss_weak_supervision: {loss_weak_supervision}"
                )
                if args.use_semantic_privileged_training:
                    log_message += (
                        f", loss_semantic_region: {loss_semantic_region.item()}, "
                        f"loss_semantic_relation: {loss_semantic_relation.item()}, "
                        f"semantic_region_anchors: "
                        f"{float(region_result['valid_anchors'].item()):.0f}, "
                        f"semantic_region_explicit_neg: "
                        f"{float(region_result['explicit_negative_anchors'].item()):.0f}, "
                        f"semantic_region_fallback_neg: "
                        f"{float(region_result['fallback_negative_anchors'].item()):.0f}, "
                        f"semantic_relation_anchors: "
                        f"{float(relation_result['valid_anchors'].item()):.0f}, "
                        f"semantic_relation_explicit_neg: "
                        f"{float(relation_result['explicit_negative_anchors'].item()):.0f}, "
                        f"semantic_relation_fallback_neg: "
                        f"{float(relation_result['fallback_negative_anchors'].item()):.0f}, "
                        f"teacher_margin: "
                        f"{float(relation_result['teacher_margin'].item()):.4f}, "
                        f"student_margin: "
                        f"{float(relation_result['student_margin'].item()):.4f}"
                    )
                logging.info(log_message)
                sys.stdout.flush()
                # The global/KL/separation/weak/semantic losses are batch means, so
                # average them across accumulation. loss_local is a sum over mined
                # triplets and must remain a sum to match the paper's batch-60 loss.
                mean_losses = (
                    loss_global
                    + loss_kl_1 * scale_factor
                    + loss_kl_2 * scale_factor
                    + loss_separate
                    + loss_weak_supervision
                    + args.lambda_semantic_region_rank * loss_semantic_region
                    + args.lambda_semantic_relation * loss_semantic_relation
                )
                loss_for_backward = (
                    mean_losses / accumulation_group_size + args.lambda_local * loss_local
                )
                displayed_loss = mean_losses + args.lambda_local * loss_local
                epoch_local_losses.append(loss_local.item())
                epoch_semantic_region_losses.append(loss_semantic_region.item())
                epoch_semantic_relation_losses.append(loss_semantic_relation.item())
                epoch_semantic_region_anchors.append(float(region_result["valid_anchors"].item()))
                epoch_semantic_relation_anchors.append(
                    float(relation_result["valid_anchors"].item())
                )
                epoch_semantic_region_explicit_anchors.append(
                    float(region_result["explicit_negative_anchors"].item())
                )
                epoch_semantic_region_fallback_anchors.append(
                    float(region_result["fallback_negative_anchors"].item())
                )
                epoch_semantic_relation_explicit_anchors.append(
                    float(relation_result["explicit_negative_anchors"].item())
                )
                epoch_semantic_relation_fallback_anchors.append(
                    float(relation_result["fallback_negative_anchors"].item())
                )
                if isinstance(loss_weak_supervision, float):
                    WS_losses.append(loss_weak_supervision)
                else:
                    WS_losses.append(loss_weak_supervision.item())
                del descriptors
                del local_f
            scaler.scale(loss_for_backward).backward()
            is_optimizer_step = (
                batch_idx + 1
            ) % args.grad_accum_steps == 0 or batch_idx + 1 == micro_batches_per_epoch
            if is_optimizer_step:
                scale_before_step = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                # GradScaler silently skips optimizer.step on Inf/NaN. Do not move
                # the learning-rate schedule forward for a skipped update.
                if scaler.get_scale() >= scale_before_step:
                    scheduler.step()
                    optimizer_step += 1
                else:
                    logging.warning("Skipped an optimizer update because GradScaler found Inf/NaN.")

            # Keep track of all losses by appending them to epoch_losses
            batch_loss = displayed_loss.item()
            epoch_losses.append(batch_loss)
            del loss_for_backward
            del displayed_loss

        average_global_loss = np.mean(epoch_global_losses) if epoch_global_losses else 0.0
        average_local_loss = np.mean(epoch_local_losses) if epoch_local_losses else 0.0
        average_ws_loss = np.mean(WS_losses) if WS_losses else 0.0
        average_semantic_region_loss = (
            np.mean(epoch_semantic_region_losses) if epoch_semantic_region_losses else 0.0
        )
        average_semantic_relation_loss = (
            np.mean(epoch_semantic_relation_losses) if epoch_semantic_relation_losses else 0.0
        )
        average_semantic_region_anchors = (
            np.mean(epoch_semantic_region_anchors) if epoch_semantic_region_anchors else 0.0
        )
        average_semantic_relation_anchors = (
            np.mean(epoch_semantic_relation_anchors) if epoch_semantic_relation_anchors else 0.0
        )
        average_semantic_region_explicit_anchors = (
            np.mean(epoch_semantic_region_explicit_anchors)
            if epoch_semantic_region_explicit_anchors
            else 0.0
        )
        average_semantic_region_fallback_anchors = (
            np.mean(epoch_semantic_region_fallback_anchors)
            if epoch_semantic_region_fallback_anchors
            else 0.0
        )
        average_semantic_relation_explicit_anchors = (
            np.mean(epoch_semantic_relation_explicit_anchors)
            if epoch_semantic_relation_explicit_anchors
            else 0.0
        )
        average_semantic_relation_fallback_anchors = (
            np.mean(epoch_semantic_relation_fallback_anchors)
            if epoch_semantic_relation_fallback_anchors
            else 0.0
        )
        average_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        epoch_log = (
            f"Finished epoch {epoch_num:02d} in {str(datetime.now() - epoch_start_time)[:-7]}, "
            f"average epoch global loss = {average_global_loss:.4f}, average epoch local loss = {average_local_loss:.7f}, "
            f"average epoch ws loss = {average_ws_loss:.7f}, "
        )
        if args.use_semantic_privileged_training:
            epoch_log += (
                f"average semantic region loss = {average_semantic_region_loss:.7f}, "
                f"average semantic relation loss = {average_semantic_relation_loss:.7f}, "
                f"average semantic region anchors = {average_semantic_region_anchors:.2f}, "
                f"average semantic relation anchors = {average_semantic_relation_anchors:.2f}, "
                f"average semantic region explicit/fallback anchors = "
                f"{average_semantic_region_explicit_anchors:.2f}/"
                f"{average_semantic_region_fallback_anchors:.2f}, "
                f"average semantic relation explicit/fallback anchors = "
                f"{average_semantic_relation_explicit_anchors:.2f}/"
                f"{average_semantic_relation_fallback_anchors:.2f}, "
            )
        epoch_log += (
            f"average epoch total loss = {average_loss:.6f}, "
            f"learning rates = {[group['lr'] for group in optimizer.param_groups]}"
        )
        logging.info(epoch_log)

        if args.skip_eval:
            util.save_checkpoint(
                args,
                make_checkpoint_state(
                    epoch_num=epoch_num,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    optimizer_step=optimizer_step,
                    best_r5=best_r5,
                    not_improved_num=not_improved_num,
                    cross_batch_loss=cross_batch_loss,
                ),
                is_best=False,
                filename=f"epoch_{epoch_num:02d}_model.pth",
                recalls_rerank=None,
            )
            continue

        # Compute recalls on test set

        from evaluation import evaluate

        result = evaluate(args, test_ds, model)
        recalls_rerank = result["MNN"]
        is_best = recalls_rerank[1] > best_r5

        # If recall@5 did not improve for "many" epochs, stop training
        if is_best:
            logging.info(
                f"Improved: previous best R@5 = {best_r5:.2f}, current R@5 = {(recalls_rerank[1]):.2f}"
            )
            best_r5 = float(recalls_rerank[1])
            not_improved_num = 0
        else:
            not_improved_num += 1
            logging.info(
                f"Not improved: {not_improved_num} / {args.patience}: best R@5 = {best_r5:.2f}, current R@5 = {(recalls_rerank[1]):.2f}"
            )

        # Save after updating early-stopping state so resume is exact.
        util.save_checkpoint(
            args,
            make_checkpoint_state(
                epoch_num=epoch_num,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                optimizer_step=optimizer_step,
                best_r5=best_r5,
                not_improved_num=not_improved_num,
                cross_batch_loss=cross_batch_loss,
                recalls=recalls_rerank.tolist(),
            ),
            is_best,
            filename="model.pth",
            recalls_rerank=recalls_rerank,
        )

        if not_improved_num >= args.patience:
            logging.info(
                f"Performance did not improve for {not_improved_num} epochs. Stop training."
            )
            break

    if args.skip_eval:
        logging.info("Training finished without evaluation.")
    else:
        logging.info(f"Best R@5: {best_r5:.2f}")
    logging.info(
        f"Trained for {epoch_num + 1:02d} epochs, in total in {str(datetime.now() - start_time)[:-7]}"
    )


if __name__ == "__main__":
    main()
