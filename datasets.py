# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
import csv
import json
from collections import defaultdict
from pathlib import Path
import os
import torch
import numpy as np
from glob import glob
from PIL import Image
from os.path import join
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.neighbors import NearestNeighbors


base_transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def path_to_pil_img(path):
    return Image.open(path).convert("RGB")


class BaseDataset(data.Dataset):
    """Dataset with images from database and queries, used for inference (testing and building cache)."""

    def __init__(self, args, datasets_folder="datasets", dataset_name="pitts30k", split="train"):
        super().__init__()
        self.args = args
        self.dataset_name = dataset_name

        # Modify the folder structure based on specific dataset names
        if dataset_name in ["SF_XL_Occlusion", "SF_XL_Night"]:
            image_folder = "processed"
            dataset_name = "sf_xl"
        elif dataset_name in [
            "SVOX_Night",
            "SVOX_Rain",
            "SVOX_Sun",
            "SVOX_Snow",
            "SVOX_Overcast",
            "SVOX",
        ]:
            image_folder = "images"
            dataset_name = "svox"
        else:
            image_folder = "images"

        self.dataset_folder = join(datasets_folder, dataset_name, image_folder, split)
        if not os.path.exists(self.dataset_folder):
            raise FileNotFoundError(f"Folder {self.dataset_folder} does not exist")

        self.resize = args.resize

        # Determine the correct folders based on dataset_name
        if self.dataset_name in [
            "SVOX_Night",
            "SVOX_Rain",
            "SVOX_Sun",
            "SVOX_Snow",
            "SVOX_Overcast",
            "SVOX",
        ]:
            database_folder = join(self.dataset_folder, "gallery")
            if self.dataset_name == "SVOX_Night":
                queries_folder = join(self.dataset_folder, "queries_night")
            elif self.dataset_name == "SVOX_Rain":
                queries_folder = join(self.dataset_folder, "queries_rain")
            elif self.dataset_name == "SVOX_Sun":
                queries_folder = join(self.dataset_folder, "queries_sun")
            elif self.dataset_name == "SVOX_Snow":
                queries_folder = join(self.dataset_folder, "queries_snow")
            elif self.dataset_name == "SVOX_Overcast":
                queries_folder = join(self.dataset_folder, "queries_overcast")
            elif self.dataset_name == "SVOX":
                queries_folder = join(self.dataset_folder, "queries")
        elif self.dataset_name in ["SF_XL_Occlusion", "SF_XL_Night"]:
            database_folder = join(self.dataset_folder, "database")
            if self.dataset_name == "SF_XL_Occlusion":
                queries_folder = join(self.dataset_folder, "queries_occlusion")
            elif self.dataset_name == "SF_XL_Night":
                queries_folder = join(self.dataset_folder, "queries_night")
        else:
            database_folder = join(self.dataset_folder, "database")
            queries_folder = join(self.dataset_folder, "queries")

        if not os.path.exists(database_folder):
            raise FileNotFoundError(f"Folder {database_folder} does not exist")
        if not os.path.exists(queries_folder):
            raise FileNotFoundError(f"Folder {queries_folder} does not exist")
        self.database_paths = sorted(glob(join(database_folder, "**", "*.jpg"), recursive=True))
        self.queries_paths = sorted(glob(join(queries_folder, "**", "*.jpg"), recursive=True))

        self.database_utms = np.array(
            [
                (os.path.basename(path).split("@")[1], os.path.basename(path).split("@")[2])
                for path in self.database_paths
            ]
        ).astype(np.float64)
        self.queries_utms = np.array(
            [
                (os.path.basename(path).split("@")[1], os.path.basename(path).split("@")[2])
                for path in self.queries_paths
            ]
        ).astype(np.float64)

        # Find soft_positives_per_query, which are within val_positive_dist_threshold (deafult 25 meters)
        knn = NearestNeighbors(n_jobs=-1)
        knn.fit(self.database_utms)
        self.soft_positives_per_query = knn.radius_neighbors(
            self.queries_utms, radius=args.val_positive_dist_threshold, return_distance=False
        )

        self.images_paths = list(self.database_paths) + list(self.queries_paths)

        self.database_num = len(self.database_paths)
        self.queries_num = len(self.queries_paths)

    def __getitem__(self, index):
        img = path_to_pil_img(self.images_paths[index])
        img = base_transform(img)

        return transforms.functional.resize(img, self.resize), index

    def __len__(self):
        return len(self.images_paths)

    def __repr__(self):
        return f"< {self.__class__.__name__}, {self.dataset_name} - #database: {self.database_num}; #queries: {self.queries_num} >"

    def get_positives(self):
        return self.soft_positives_per_query


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def indexed_images(folder):
    folder = Path(folder)
    paths = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    by_index = {}
    for path in paths:
        try:
            by_index[int(path.stem)] = path
        except ValueError:
            continue
    return by_index, paths


def choose_index_base(values, database_num, explicit_base):
    if explicit_base in {"0", "1"}:
        return int(explicit_base)
    values = np.asarray(values, dtype=np.int64)
    values = values[(values >= 0)]
    if values.size == 0:
        return 0
    if values.max() == database_num:
        return 1
    return 0


def normalize_positive_indices(values, database_num, explicit_base="auto"):
    values = np.asarray(values)
    if values.dtype == np.bool_ and values.ndim == 1 and values.size == database_num:
        return np.flatnonzero(values)

    if values.ndim == 0:
        values = values.reshape(1)
    values = values.reshape(-1)
    values = values[~np.equal(values, None)]
    if values.size == 0:
        return np.empty(0, dtype=np.int64)

    values = values.astype(np.float64)
    values = values[np.isfinite(values)]
    values = values[values >= 0].astype(np.int64)
    if values.size == 0:
        return np.empty(0, dtype=np.int64)

    index_base = choose_index_base(values, database_num, explicit_base)
    if index_base == 1:
        values = values - 1
    values = values[(values >= 0) & (values < database_num)]
    return np.unique(values.astype(np.int64))


def normalize_combined_positive_indices(
    values,
    database_num,
    combined_num,
    database_offset,
    explicit_base="auto",
):
    values = np.asarray(values)
    if values.dtype == np.bool_ and values.ndim == 1 and values.size == combined_num:
        values = np.flatnonzero(values)
    else:
        if values.ndim == 0:
            values = values.reshape(1)
        values = values.reshape(-1)
        values = values[~np.equal(values, None)]
        if values.size == 0:
            return np.empty(0, dtype=np.int64)

        values = values.astype(np.float64)
        values = values[np.isfinite(values)]
        values = values[values >= 0].astype(np.int64)

    if values.size == 0:
        return np.empty(0, dtype=np.int64)

    index_base = choose_index_base(values, combined_num, explicit_base)
    if index_base == 1:
        values = values - 1
    values = values - database_offset
    values = values[(values >= 0) & (values < database_num)]
    return np.unique(values.astype(np.int64))


def positives_from_combined_sped_values(values, queries_num, database_num, explicit_base):
    combined_num = queries_num + database_num
    if len(values) != combined_num:
        return None

    candidate_specs = [
        (values[database_num:combined_num], 0),
        (values[:queries_num], queries_num),
        (values[:queries_num], 0),
    ]
    candidates = []
    for query_values, database_offset in candidate_specs:
        positives = [
            normalize_combined_positive_indices(
                item,
                database_num=database_num,
                combined_num=combined_num,
                database_offset=database_offset,
                explicit_base=explicit_base,
            )
            for item in query_values
        ]
        non_empty = sum(len(item) > 0 for item in positives)
        total = sum(len(item) for item in positives)
        candidates.append((non_empty, total, positives))

    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def load_amstertime(dataset_dir):
    dataset_dir = Path(dataset_dir)
    csv_path = dataset_dir / "image_pairs.csv"
    new_by_index, _ = indexed_images(dataset_dir / "new")
    old_by_index, _ = indexed_images(dataset_dir / "old")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    if not new_by_index or not old_by_index:
        raise FileNotFoundError("AmsterTime needs numeric images under new/ and old/.")

    positive_old_by_new = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            new_idx = int(row["new_num"])
            old_idx = int(row["old_num"])
            if new_idx in new_by_index and old_idx in old_by_index:
                positive_old_by_new[new_idx].append(old_idx)

    database_indices = sorted(old_by_index)
    database_index_by_num = {old_idx: idx for idx, old_idx in enumerate(database_indices)}
    query_indices = sorted(idx for idx in positive_old_by_new if idx in new_by_index)

    database_paths = [old_by_index[idx] for idx in database_indices]
    query_paths = [new_by_index[idx] for idx in query_indices]
    positives = []
    for new_idx in query_indices:
        pos = [
            database_index_by_num[old_idx]
            for old_idx in positive_old_by_new[new_idx]
            if old_idx in database_index_by_num
        ]
        positives.append(np.asarray(sorted(set(pos)), dtype=np.int64))
    return database_paths, query_paths, positives


def positives_from_sped_array(gt, queries_num, database_num, explicit_base):
    if isinstance(gt, np.ndarray) and gt.dtype == object and gt.shape == ():
        gt = gt.item()

    if isinstance(gt, dict):
        for key in ("positives", "ground_truth", "groundtruth", "gt"):
            if key in gt:
                return positives_from_sped_array(gt[key], queries_num, database_num, explicit_base)
        positives = []
        for query_idx in range(queries_num):
            item = gt.get(query_idx, gt.get(str(query_idx), []))
            positives.append(normalize_positive_indices(item, database_num, explicit_base))
        return positives

    gt = np.asarray(gt)
    if gt.dtype == object:
        if gt.ndim == 2 and gt.shape[0] == queries_num:
            if gt.shape[1] == 2:
                return [
                    normalize_positive_indices(row[1], database_num, explicit_base) for row in gt
                ]
            return [normalize_positive_indices(row, database_num, explicit_base) for row in gt]
        values = list(gt.reshape(-1))
        combined_positives = positives_from_combined_sped_values(
            values,
            queries_num,
            database_num,
            explicit_base,
        )
        if combined_positives is not None:
            return combined_positives
        if len(values) != queries_num:
            raise ValueError(
                f"Object groundtruth length {len(values)} != queries_num {queries_num}"
            )
        return [normalize_positive_indices(item, database_num, explicit_base) for item in values]

    gt = np.asarray(gt)
    if gt.ndim == 1:
        if gt.size != queries_num:
            raise ValueError(f"1D groundtruth length {gt.size} != queries_num {queries_num}")
        return [normalize_positive_indices(value, database_num, explicit_base) for value in gt]

    if gt.ndim == 2 and gt.shape == (queries_num, database_num):
        if gt.dtype == np.bool_ or np.isin(gt, [0, 1]).all():
            return [np.flatnonzero(row).astype(np.int64) for row in gt]

    if gt.ndim == 2 and gt.shape[0] == queries_num:
        return [normalize_positive_indices(row, database_num, explicit_base) for row in gt]

    if gt.ndim == 2 and gt.shape[1] == 2:
        pairs = gt.astype(np.int64)
        query_base = 1 if pairs[:, 0].min() >= 1 and pairs[:, 0].max() == queries_num else 0
        ref_base = choose_index_base(pairs[:, 1], database_num, explicit_base)
        groups = defaultdict(list)
        for query_idx, ref_idx in pairs:
            query_idx -= query_base
            ref_idx -= ref_base
            if 0 <= query_idx < queries_num and 0 <= ref_idx < database_num:
                groups[int(query_idx)].append(int(ref_idx))
        return [
            np.asarray(sorted(set(groups.get(query_idx, []))), dtype=np.int64)
            for query_idx in range(queries_num)
        ]

    raise ValueError(f"Unsupported SPED groundtruth shape {gt.shape}, dtype {gt.dtype}")


def load_spedtest(dataset_dir, explicit_base):
    dataset_dir = Path(dataset_dir)
    query_by_index, query_paths = indexed_images(dataset_dir / "query")
    ref_by_index, ref_paths = indexed_images(dataset_dir / "ref")
    gt_path = dataset_dir / "ground_truth_new.npy"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing {gt_path}")
    if not query_paths or not ref_paths:
        raise FileNotFoundError("SPEDTEST needs images under query/ and ref/.")

    if query_by_index:
        query_paths = [query_by_index[idx] for idx in sorted(query_by_index)]
    if ref_by_index:
        ref_paths = [ref_by_index[idx] for idx in sorted(ref_by_index)]

    gt = np.load(gt_path, allow_pickle=True)
    positives = positives_from_sped_array(gt, len(query_paths), len(ref_paths), explicit_base)
    return ref_paths, query_paths, positives


def load_show_groundtruth(dataset_dir):
    dataset_dir = Path(dataset_dir)
    gt_path = dataset_dir / "show_groundtruth.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing {gt_path}")

    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    database_records = sorted(payload["database"], key=lambda item: item["index"])
    query_records = sorted(payload["queries"], key=lambda item: item["index"])

    database_paths = [dataset_dir / record["path"] for record in database_records]
    query_paths = [dataset_dir / record["path"] for record in query_records]
    positives = [np.asarray(record["positive_indices"], dtype=np.int64) for record in query_records]
    return database_paths, query_paths, positives


def load_explicit_dataset(dataset_dir, dataset_name, explicit_base):
    dataset_dir = Path(dataset_dir)
    if (dataset_dir / "show_groundtruth.json").exists():
        return load_show_groundtruth(dataset_dir)
    if (
        (dataset_dir / "image_pairs.csv").exists()
        and (dataset_dir / "new").exists()
        and (dataset_dir / "old").exists()
    ):
        return load_amstertime(dataset_dir)
    if (
        (dataset_dir / "ground_truth_new.npy").exists()
        and (dataset_dir / "query").exists()
        and (dataset_dir / "ref").exists()
    ):
        return load_spedtest(dataset_dir, explicit_base)
    raise ValueError(
        f"Do not know how to load explicit groundtruth dataset: {dataset_name} at {dataset_dir}"
    )


class ExplicitGroundTruthDataset(torch.utils.data.Dataset):
    def __init__(self, args, dataset_dir, dataset_name):
        self.args = args
        self.dataset_name = dataset_name
        self.resize = args.resize
        database_paths, query_paths, positives = load_explicit_dataset(
            dataset_dir,
            dataset_name,
            args.gt_index_base,
        )
        non_empty = [idx for idx, pos in enumerate(positives) if len(pos) > 0]
        self.database_paths = [str(path) for path in database_paths]
        self.queries_paths = [str(query_paths[idx]) for idx in non_empty]
        self.soft_positives_per_query = [positives[idx] for idx in non_empty]
        self.images_paths = self.database_paths + self.queries_paths
        self.database_num = len(self.database_paths)
        self.queries_num = len(self.queries_paths)
        if self.queries_num == 0:
            raise ValueError(f"No queries with positive references found for {dataset_name}.")

    def __getitem__(self, index):
        img = path_to_pil_img(self.images_paths[index])
        img = base_transform(img)
        img = transforms.functional.resize(img, self.resize)
        return img, index

    def __len__(self):
        return len(self.images_paths)

    def __repr__(self):
        return (
            f"< {self.__class__.__name__}, {self.dataset_name} - "
            f"#database: {self.database_num}; #queries: {self.queries_num} >"
        )

    def get_positives(self):
        return self.soft_positives_per_query


def load_dataset(args, root, name):
    """Dispatch by ground truth format, keeping the database before the queries."""
    folder = Path(root) / name
    if any(
        (folder / f).is_file()
        for f in ("show_groundtruth.json", "image_pairs.csv", "ground_truth_new.npy")
    ):
        return ExplicitGroundTruthDataset(args, folder, name)
    return BaseDataset(args, root, name, "test")
