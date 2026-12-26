"""Command-line options shared by training and evaluation."""

import argparse


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args(training=False):
    p = argparse.ArgumentParser(description="DLS-VPR", allow_abbrev=False)
    add = p.add_argument
    add("--foundation_model", choices=["dinov2", "dinov3"], default="dinov2")
    add("--model_name", help="Default: dinov2_vitl14 or dinov3_vitl16")
    add("--dino_repo_path", "--dinov2_repo_path", "--dinov3_repo_path", required=True)
    add("--dino_weights_path", "--dinov2_weights_path", "--dinov3_weights_path", required=True)
    add("--topk_patches", type=positive, default=225)
    add("--resize", type=positive, nargs=2, metavar=("HEIGHT", "WIDTH"))
    add("--device", choices=["cpu", "cuda"], default="cuda")
    add("--num_workers", type=int, default=4)
    add("--seed", type=int, default=0)
    add("--save_dir", default="dls_vpr")
    add("--resume", required=not training, help="DLS-VPR checkpoint")
    add("--infer_batch_size", type=positive, default=8)
    add("--rerank_depth", type=positive, default=75)
    add("--match_batch_size", type=positive, default=4, help="Candidates per MNN computation")
    add(
        "--efficient_ram_testing",
        action="store_true",
        help="Recompute local features in small query groups",
    )
    add("--query_batch_size", type=positive, default=4)
    add("--val_positive_dist_threshold", type=float, default=25)
    add("--gt_index_base", choices=["auto", "0", "1"], default="auto")
    add(
        "--dataset_root",
        "--eval_datasets_folder",
        dest="eval_datasets_folder",
        required=not training,
    )
    if training:
        add("--eval_dataset_name", default="Pitts250ktest")
        add("--skip_eval", action="store_true")
        add("--train_batch_size", type=positive, default=15, help="Places per batch")
        add("--epochs_num", type=positive, default=5)
        add("--grad_accum_steps", type=positive, default=1)
        add("--cross_batch_memory_size", type=int, default=0)
        add("--patience", type=positive, default=10)
        add("--optim", choices=["adamw", "adam", "sgd"], default="adamw")
        add("--lr", type=float, default=6e-5)
        add("--backbone_lr", type=float, default=1e-5)
        add("--warmup_epochs", type=float, default=0.25)
        add("--min_lr_ratio", type=float, default=0.1)
        add("--init_checkpoint")
        add("--resume_constant_lr", action="store_true")
        add("--gsv_cities_path", required=True)
        add("--gsv_subset_file", help="CSV manifest of place_id and image_name")
        add("--gsv_cities", nargs="+")
        add("--gsv_img_per_place", type=positive, default=4)
        add("--gsv_min_img_per_place", type=positive, default=4)
        add("--gsv_random_sample_from_each_place", action="store_true")
        add("--photometric_augment", action="store_true")
        add(
            "--use_semantic_privileged_training",
            action="store_true",
            help="Enable the two DLS losses",
        )
        add("--use_explicit_hard_negative_sampling", action="store_true")
        add("--semantic_cache_path")
        add("--semantic_min_quality", type=float, default=0.08)
        add("--semantic_privileged_region_dim", type=positive, default=128)
        add("--semantic_privileged_hidden_dim", type=positive, default=256)
        add("--lambda_local", type=float, default=1.0)
        add("--lambda_semantic_region_rank", type=float, default=0.25)
        add("--lambda_semantic_relation", type=float, default=0.25)
        add("--semantic_region_rank_margin", type=float, default=0.10)
        add("--semantic_relation_margin", type=float, default=0.10)
        add("--semantic_relation_min_teacher_margin", type=float, default=0.05)
        add("--semantic_relation_min_teacher_advantage", type=float, default=0.05)
    else:
        add("--dataset_names", "--dataset_name", nargs="+", required=True)
        add("--recall_values", type=positive, nargs="+", default=[1, 5, 10])
        add("--global_only", action="store_true", help="Skip MNN")
    args = p.parse_args()
    patch = 14 if args.foundation_model == "dinov2" else 16
    if args.resize is None:
        size = (322 if patch == 14 else 320) if training else (504 if patch == 14 else 512)
        args.resize = [size, size]
    if any(dim % patch for dim in args.resize):
        p.error(f"Image dimensions must be multiples of {patch}")
    if (args.resize[0] // patch) * (args.resize[1] // patch) < 64:
        p.error("The input must contain at least 64 backbone patches")
    if args.num_workers < 0 or args.val_positive_dist_threshold <= 0:
        p.error("Invalid worker count or positive radius")
    if training:
        args.recall_values = [1, 5, 10]
        args.global_only = False
        if not args.skip_eval and not args.eval_datasets_folder:
            p.error("Provide --dataset_root for validation or set --skip_eval")
        if args.init_checkpoint and args.resume:
            p.error("Use only one of --init_checkpoint and --resume")
        if args.use_semantic_privileged_training and not args.semantic_cache_path:
            p.error("DLS training requires --semantic_cache_path")
        if args.use_explicit_hard_negative_sampling and not args.use_semantic_privileged_training:
            p.error("Explicit negative sampling requires --use_semantic_privileged_training")
        if args.semantic_cache_path and not args.use_semantic_privileged_training:
            p.error("Set --use_semantic_privileged_training to use the supplied cache")
        if args.gsv_img_per_place < 2 or args.gsv_img_per_place > args.gsv_min_img_per_place:
            p.error("Expected 2 <= gsv_img_per_place <= gsv_min_img_per_place")
        if min(args.lr, args.backbone_lr) <= 0 or not 0 <= args.min_lr_ratio <= 1:
            p.error("Invalid learning rate or schedule")
        if (
            min(
                args.warmup_epochs,
                args.cross_batch_memory_size,
                args.lambda_local,
                args.lambda_semantic_region_rank,
                args.lambda_semantic_relation,
            )
            < 0
        ):
            p.error("Warmup, memory size and loss weights must be nonnegative")
    return args
