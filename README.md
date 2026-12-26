<h1 align="center">DLS-VPR</h1>
<h3 align="center">Visual Place Recognition with Discriminative Landmark Supervision</h3>

<p align="center">
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.7.1-EF552D?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://github.com/facebookresearch/dinov2"><img alt="DINOv2 ViT-L/14" src="https://img.shields.io/badge/DINOv2-ViT--L%2F14-5651C9"></a>
  <a href="#performance"><img alt="Six VPR benchmarks" src="https://img.shields.io/badge/VPR-6_benchmarks-087E74"></a>
</p>

<p align="center">
  <a href="#summary"><b>Summary</b></a> &nbsp;·&nbsp;
  <a href="#performance"><b>Performance</b></a> &nbsp;·&nbsp;
  <a href="#visualization"><b>Visualization</b></a> &nbsp;·&nbsp;
  <a href="#setup"><b>Setup</b></a> &nbsp;·&nbsp;
  <a href="#evaluation"><b>Evaluation</b></a> &nbsp;·&nbsp;
  <a href="#training"><b>Training</b></a>
</p>

## Summary

**DLS-VPR** learns to recognize a place across years by identifying landmarks that distinguish it from visually similar places. A multimodal large language model (MLLM) describes these landmarks, and SAM 3 locates them in each view. The resulting masks guide training. **At inference, the model needs only RGB images.**

<p align="center">
  <a href="assets/landmark-supervision.png"><img src="assets/landmark-supervision.png" width="94%" alt="Four views of one place and two hard negatives guide the MLLM. SAM 3 highlights the same garage door in 2009 and 2019."></a>
</p>

<p align="center"><em>Ten years apart, the same garage door provides a training signal for place recognition.</em></p>

## Performance

Recall@K (%) from the paper with **DINOv2 ViT-L/14** at **504 × 504**. The first stage retrieves candidates with an 8,448-dimensional global descriptor. The second stage reorders the top 75 using mutual nearest neighbor (MNN) matches.

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="left">Dataset</th>
      <th colspan="3">Global retrieval</th>
      <th colspan="3">MNN re-ranking</th>
    </tr>
    <tr><th>R@1</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>Pitts250k-test</td>
      <td align="center">96.7</td><td align="center">99.2</td><td align="center">99.5</td>
      <td align="center"><b>97.0</b></td><td align="center">99.4</td><td align="center">99.8</td>
    </tr>
    <tr>
      <td>MSLS-challenge</td>
      <td align="center">79.8</td><td align="center">90.7</td><td align="center">92.6</td>
      <td align="center"><b>80.9</b></td><td align="center">91.4</td><td align="center">93.2</td>
    </tr>
    <tr>
      <td>Tokyo24/7</td>
      <td align="center">97.8</td><td align="center">99.0</td><td align="center">99.4</td>
      <td align="center"><b>98.2</b></td><td align="center">99.3</td><td align="center">99.6</td>
    </tr>
    <tr>
      <td>SPED</td>
      <td align="center">93.3</td><td align="center">98.0</td><td align="center">98.4</td>
      <td align="center"><b>94.1</b></td><td align="center">98.4</td><td align="center">98.5</td>
    </tr>
    <tr>
      <td>AmsterTime</td>
      <td align="center">66.3</td><td align="center">88.5</td><td align="center">91.6</td>
      <td align="center"><b>68.3</b></td><td align="center">89.0</td><td align="center">91.8</td>
    </tr>
    <tr>
      <td>Chongqing-Surv</td>
      <td align="center">67.1</td><td align="center">83.6</td><td align="center">87.0</td>
      <td align="center"><b>72.8</b></td><td align="center">88.3</td><td align="center">91.8</td>
    </tr>
  </tbody>
</table>

<p align="center"><sub>Bold values mark the higher R@1 for each dataset.</sub></p>

<details>
<summary><b>Compare with other VPR methods</b> · Table 2 from the paper</summary>

<p align="center">
  <a href="assets/benchmark-comparison.png"><img src="assets/benchmark-comparison.png" width="100%" alt="Comparison against 16 VPR methods on Pitts250k-test, MSLS-challenge, Tokyo24/7 and SPED."></a>
</p>

An asterisk marks methods that use re-ranking. Bold and underlined values indicate the best and second-best results for each metric.

</details>

## Visualization

**Chongqing-Surv** pairs street-level queries with elevated surveillance views. Each row shows a query and the top result from four methods. Green borders mark correct matches and red borders mark errors.

<p align="center">
  <a href="assets/chongqing-surv.png"><img src="assets/chongqing-surv.png" width="94%" alt="Five examples of top-1 retrieval on Chongqing-Surv, comparing DLS-VPR, FoL, D²-VPR and A2GC."></a>
</p>

In the second row, several candidates show stairs leading underground. DLS-VPR retrieves the entrance with the same stone walls and surrounding street layout despite the change in viewpoint.

## Setup

Run the following commands from the repository root. The example uses CUDA 12.6. For other platforms, choose a compatible [PyTorch build](https://pytorch.org/get-started/locally/).

```bash
conda create -n dls-vpr python=3.11 -y
conda activate dls-vpr
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python train.py --help
python eval.py --help
```

Use a local [DINOv2](https://github.com/facebookresearch/dinov2) checkout and the matching ViT-L/14 pretrained weights. Set the paths below to your local files.

```bash
export DINO_REPO=/path/to/dinov2
export DINO_WEIGHTS=/path/to/dinov2_vitl14_pretrain.pth
export DATA_ROOT=/path/to/benchmarks
export CHECKPOINT=/path/to/epoch_04_model.pth
```

> [!NOTE]
> Evaluation requires a trained DLS-VPR checkpoint in addition to the backbone weights. This repository provides the model, training and evaluation code. You will need to supply the datasets and weights. The offline annotation tools and landmark cache are not included.

## Evaluation

[eval.py](eval.py) reads both coordinate-based and explicit ground truth. Pass the folder names of the benchmarks available under `DATA_ROOT`.

```bash
python eval.py \
  --dino_repo_path "$DINO_REPO" --dino_weights_path "$DINO_WEIGHTS" \
  --resume "$CHECKPOINT" --dataset_root "$DATA_ROOT" \
  --dataset_names Pitts250ktest Tokyo247 SPEDTEST AmsterTime ChongQing \
  --resize 504 504 --rerank_depth 75 --recall_values 1 5 10 \
  --efficient_ram_testing
```

The output file `results/<save_dir>/<timestamp>/results.csv` contains **Global** and **MNN** recall for each dataset. The [re-ranking score](evaluation.py) counts reciprocal local matches with cosine similarity **strictly above 0.7**. Ties preserve the global retrieval order.

<details>
<summary><b>Dataset layouts and ground truth</b></summary>

| Input format | Files under each dataset directory |
| --- | --- |
| Coordinates | `images/test/database/` and `images/test/queries/` with JPG filenames such as `@easting@northing@id.jpg`. The default positive radius is 25 m. |
| AmsterTime | Numeric filenames in `new/` and `old/`, plus `image_pairs.csv` with `new_num,old_num`. |
| SPED | `query/`, `ref/` and `ground_truth_new.npy`. Use `--gt_index_base 0` or `1` if indexing is ambiguous. |
| Explicit pairs | `show_groundtruth.json` with relative paths and zero-based positive database indices. This format also supports converted benchmarks with known positives. |

**Example of `show_groundtruth.json`**

```json
{
  "database": [
    {"index": 0, "path": "ref/000.jpg"},
    {"index": 1, "path": "ref/001.jpg"}
  ],
  "queries": [
    {"index": 0, "path": "query/000.jpg", "positive_indices": [1]}
  ]
}
```

Indices refer to positions in the database sorted by `index`. Queries without positives are excluded for explicit ground truth. Use trusted local files for checkpoints and serialized annotations.

</details>

<details>
<summary><b>CPU evaluation and memory settings</b></summary>

| Option | Effect |
| --- | --- |
| `--global_only` | Report only first-stage recall. |
| `--device cpu` | Evaluate on the CPU. |
| `--efficient_ram_testing` | Recompute local descriptors for each query group and its candidates. Omit this flag to cache all local descriptors in host memory. |
| `--query_batch_size` | Reduce this value to lower host memory use in the memory-efficient mode. |
| `--match_batch_size` | Reduce this value to match fewer candidates at once on the GPU. |

</details>

## Training

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="100%" alt="DLS-VPR framework. Offline landmark construction supplies masks and hard negatives to the training-only semantic region supervision module."></a>
</p>

**Region ranking** uses the masks to pool local features. A quality-weighted loss pushes the weakest match of the same landmark above the strongest match from a different place.

**Selective relation distillation** transfers the regional ordering to the global descriptor when the region branch separates positive and negative images confidently and by a larger margin than the global branch.

### Prepare GSV-Cities

Use the original [GSV-Cities](https://github.com/amaralibey/gsv-cities) images and metadata together with a cross-temporal image manifest and a landmark cache. Prepare both files offline before training.

```text
GSV-Cities/
├── Dataframes/<city>.csv
├── Images/<city>/<image_name>.jpg
└── semantics/
    ├── temporal_images.csv
    └── landmarks.pt
```

<details>
<summary><b>Build the image manifest and assign landmark IDs</b></summary>

1. Select four views per place spanning early and late captures. Store one row per image in `temporal_images.csv` with columns `place_id,image_name`. The loader adds `100000 × city_index` to each local place ID, using the city order in [GSVCities.py](dataloaders/GSVCities.py). Use these IDs consistently in both files.
2. Retrieve two hard negative places per anchor and compare the four positive views and two negative images with an MLLM. Use the descriptions to segment the positive views. Save one cache record per image, keyed by the exact basename including its extension.
3. Assign the same `landmark_id` to the same structure across views of a place. Keep the hard negative IDs consistent within each place. Masks must be aligned with the full image and share the same spatial dimensions.

</details>

<details>
<summary><b>Landmark cache format and Python example</b></summary>

Save a dictionary with `torch.save`. This example shows one record. Replace the illustrative mask and quality with the actual segmentation and score, and populate all training views.

```python
import torch

mask = torch.zeros(32, 32)
mask[8:24, 12:20] = 1
cache = {
    "meta": {"cache_size": [32, 32]},
    "items": {
        "example.jpg": {
            "place_id": 123,
            "hard_negative_place_ids": [456, 789],
            "regions": [
                {"landmark_id": "door_1", "mask": mask, "quality": 0.92, "valid": True}
            ],
        }
    },
}
torch.save(cache, "landmarks.pt")
```

Each region mask is an H × W tensor with values in [0, 1]. The loader excludes empty masks and regions below the quality threshold. When no explicit negative is present, the auxiliary losses can use valid negative regions from the batch.

</details>

### Train DLS-VPR

```bash
export GSV=/path/to/GSV-Cities
python train.py \
  --dino_repo_path "$DINO_REPO" --dino_weights_path "$DINO_WEIGHTS" \
  --gsv_cities_path "$GSV" --gsv_subset_file "$GSV/semantics/temporal_images.csv" \
  --semantic_cache_path "$GSV/semantics/landmarks.pt" \
  --use_semantic_privileged_training --use_explicit_hard_negative_sampling \
  --photometric_augment --resize 322 322 --train_batch_size 15 \
  --epochs_num 5 --optim adamw --lr 6e-5 --backbone_lr 1e-5 \
  --warmup_epochs 0.25 --min_lr_ratio 0.1 --skip_eval --save_dir dls_vpr
```

Each batch contains **15 places × 4 views**. The sampler groups hard negatives within the 15 places. Both auxiliary losses are active from the first step. Warmup applies to the learning rate.

With `--skip_eval`, checkpoints are saved as `logs/dls_vpr/<timestamp>/epoch_XX_model.pth` starting at epoch 00. For validation, replace `--skip_eval` with `--dataset_root "$DATA_ROOT" --eval_dataset_name <validation-folder>` and point it to a held-out split. Model selection uses MNN R@5. To continue training, set `--resume` and specify the total epoch count.

<details>
<summary><b>Loss settings and optional DINOv3 backbone</b></summary>

| Default | Value |
| --- | ---: |
| Minimum region quality | 0.08 |
| Region descriptor dimension | 128 |
| Region ranking / relation distillation weights | 0.25 / 0.25 |
| Region / global margins | 0.10 / 0.10 |
| Minimum teacher margin / advantage | 0.05 / 0.05 |

**Optional DINOv3 backbone.** Use `--foundation_model dinov3` and set the two DINO paths to the [DINOv3](https://github.com/facebookresearch/dinov3) source and matching ViT-L/16 weights. Follow the upstream dependencies for that backbone. Change the training and evaluation sizes to 320 × 320 and 512 × 512 respectively.

</details>

<details>
<summary><b>Code guide</b></summary>

| File | Purpose |
| --- | --- |
| [network_FoL.py](network_FoL.py) | Shared visual encoder, aggregation, local decoder and training-only region branch |
| [msrd/semantic_privileged.py](msrd/semantic_privileged.py) | Region projection, mask pooling, ranking and selective distillation |
| [msrd/semantic.py](msrd/semantic.py) | Landmark cache loading and validation |
| [msrd/hard_negative_sampler.py](msrd/hard_negative_sampler.py) | Place-level batch sampling |
| [train.py](train.py) | Optimization, validation and checkpointing |
| [datasets.py](datasets.py) | Evaluation data formats |
| [evaluation.py](evaluation.py) | Exact nearest neighbor search, MNN and Recall@K |

</details>

## Acknowledgments

DLS-VPR builds on [FoL](https://github.com/chenshunpeng/FoL) (AAAI 2025). Thanks to the authors of [GSV-Cities](https://github.com/amaralibey/gsv-cities), [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3) for their work. See [third-party notices](NOTICE.md) for attribution and the upstream license.
