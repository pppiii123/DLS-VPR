"""Evaluate a trained checkpoint on coordinate-based or explicit ground truth."""

from datetime import datetime
from pathlib import Path
import csv

import commons
import datasets
from evaluation import evaluate
from network_FoL import FoLNet
from options import parse_args
from util import load_model_checkpoint


def main():
    args = parse_args()
    out = Path("results") / args.save_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    commons.setup_logging(out)
    commons.make_deterministic(args.seed)
    model = FoLNet(
        foundation_model=args.foundation_model,
        model_name=args.model_name,
        dino_repo_path=args.dino_repo_path,
        dino_weights_path=args.dino_weights_path,
        topk_patches=args.topk_patches,
    )
    # The training checkpoint may also contain the auxiliary region projection.
    load_model_checkpoint(
        args.resume, model, allowed_unexpected_prefixes=("semantic_privileged_branch.",)
    )
    model.to(args.device)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Dataset", "Stage", *[f"R@{k}" for k in args.recall_values]])
        for name in args.dataset_names:
            dataset = datasets.load_dataset(args, args.eval_datasets_folder, name)
            result = evaluate(args, dataset, model)
            for stage, values in result.items():
                writer.writerow([name, stage, *[f"{v:.4f}" for v in values]])
            f.flush()
    print(f"Results: {out / 'results.csv'}")


if __name__ == "__main__":
    main()
