# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
# https://github.com/amaralibey/gsv-cities

import os
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

default_transform = T.Compose(
    [
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_PATH = Path("data/GSV-Cities")


def resolve_project_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


# NOTE: Can be overridden by --gsv_cities_path or the GSV_CITIES_PATH env var.
BASE_PATH = os.environ.get("GSV_CITIES_PATH", DEFAULT_BASE_PATH.as_posix())


class GSVCitiesDataset(Dataset):
    def __init__(
        self,
        cities=["London", "Boston"],
        img_per_place=4,
        min_img_per_place=4,
        random_sample_from_each_place=True,
        transform=default_transform,
        base_path=None,
        subset_file=None,
    ):
        super(GSVCitiesDataset, self).__init__()
        if base_path is None:
            base_path = BASE_PATH
        self.base_path = resolve_project_path(base_path)
        if not self.base_path.exists():
            raise FileNotFoundError(
                f"GSV-Cities folder {self.base_path} does not exist. "
                "Pass --gsv_cities_path or set GSV_CITIES_PATH."
            )
        self.cities = cities
        self.subset_file = resolve_project_path(subset_file) if subset_file else None

        assert img_per_place <= min_img_per_place, (
            f"img_per_place should be less than {min_img_per_place}"
        )
        self.img_per_place = img_per_place
        self.min_img_per_place = min_img_per_place
        self.random_sample_from_each_place = random_sample_from_each_place
        self.transform = transform

        # generate the dataframe contraining images metadata
        self.dataframe = self.__getdataframes()

        # get all unique place ids
        self.places_ids = pd.unique(self.dataframe.index)
        self.total_nb_images = len(self.dataframe)

    def __getdataframes(self):
        """
        Return one dataframe containing
        all info about the images from all cities

        This requieres DataFrame files to be in a folder
        named Dataframes, containing a DataFrame
        for each city in self.cities
        """
        city_dfs = []
        for prefix, city in enumerate(self.cities):
            csv_path = self.base_path / "Dataframes" / f"{city}.csv"
            tmp_df = pd.read_csv(csv_path)

            # Now we add a prefix to place_id, so that we
            # don't confuse, say, place number 13 of NewYork
            # with place number 13 of London ==> (0000013 and 0500013)
            # We suppose that there is no city with more than
            # 99999 images and there won't be more than 99 cities
            tmp_df["place_id"] = tmp_df["place_id"] + (prefix * 10**5)
            tmp_df = tmp_df.sample(frac=1)  # shuffle the city dataframe
            city_dfs.append(tmp_df)

        df = pd.concat(city_dfs, ignore_index=True)

        # keep only places depicted by at least min_img_per_place images
        res = df[df.groupby("place_id")["place_id"].transform("size") >= self.min_img_per_place]

        if self.subset_file is not None:
            subset = pd.read_csv(self.subset_file)
            if "place_id" not in subset.columns:
                raise ValueError(f"Subset file {self.subset_file} must contain a place_id column.")
            subset_ids = set(subset["place_id"].astype(int).tolist())
            available_ids = set(res["place_id"].astype(int).unique().tolist())
            missing_ids = subset_ids - available_ids
            if missing_ids:
                preview = sorted(missing_ids)[:10]
                raise ValueError(
                    f"Subset file contains {len(missing_ids)} place ids not available "
                    f"after filtering with min_img_per_place={self.min_img_per_place}. "
                    f"First missing ids: {preview}"
                )
            res = res[res["place_id"].astype(int).isin(subset_ids)]
            if res.empty:
                raise ValueError(f"Subset file {self.subset_file} produced an empty dataset.")
            if "image_name" in subset.columns:
                if subset["image_name"].duplicated().any():
                    raise ValueError(
                        f"Image manifest {self.subset_file} contains duplicate image_name values."
                    )
                expected_names = set(subset["image_name"].astype(str).tolist())
                res = res.copy()
                res["_image_name"] = res.apply(self.get_img_name_from_columns, axis=1)
                available_names = set(res["_image_name"].astype(str).tolist())
                missing_names = expected_names - available_names
                if missing_names:
                    preview = sorted(missing_names)[:10]
                    raise ValueError(
                        f"Image manifest contains {len(missing_names)} images not "
                        f"available in GSV metadata. First missing names: {preview}"
                    )
                res = res[res["_image_name"].isin(expected_names)].drop(columns=["_image_name"])
                selected_counts = res.groupby("place_id").size()
                bad_counts = selected_counts[selected_counts != self.img_per_place]
                if not bad_counts.empty:
                    preview = {
                        int(place_id): int(count) for place_id, count in bad_counts.head(10).items()
                    }
                    raise ValueError(
                        f"Image manifest must select exactly {self.img_per_place} "
                        f"images per place; first invalid counts: {preview}"
                    )
        return res.set_index("place_id")

    def __getitem__(self, index):
        place_id = self.places_ids[index]

        # get the place in form of a dataframe (each row corresponds to one image)
        place = self.dataframe.loc[place_id]

        # sample K images (rows) from this place
        # we can either sort and take the most recent k images
        # or randomly sample them
        if self.random_sample_from_each_place:
            place = place.sample(n=self.img_per_place)
        else:  # always get the same most recent images
            place = place.sort_values(by=["year", "month", "lat"], ascending=False)
            place = place[: self.img_per_place]

        imgs = []
        img_names = []
        for i, row in place.iterrows():
            img_name = self.get_img_name(row)
            img_path = self.base_path / "Images" / row["city_id"] / img_name
            img = self.image_loader(img_path)

            if self.transform is not None:
                img = self.transform(img)

            imgs.append(img)
            img_names.append(img_name)

        # NOTE: contrary to image classification where __getitem__ returns only one image
        # in GSVCities, we return a place, which is a Tesor of K images (K=self.img_per_place)
        # this will return a Tensor of shape [K, channels, height, width]. This needs to be taken into account
        # in the Dataloader (which will yield batches of shape [BS, K, channels, height, width])
        return torch.stack(imgs), torch.tensor(place_id).repeat(self.img_per_place), img_names

    def __len__(self):
        """Denotes the total number of places (not images)"""
        return len(self.places_ids)

    @staticmethod
    def image_loader(path):
        return Image.open(path).convert("RGB")

    @staticmethod
    def get_img_name(row):
        # given a row from the dataframe
        # return the corresponding image name

        city = row["city_id"]

        # now remove the two digit we added to the id
        # they are superficially added to make ids different
        # for different cities
        pl_id = row.name % 10**5  # row.name stores the prefixed place ID
        pl_id = str(pl_id).zfill(7)

        panoid = row["panoid"]
        year = str(row["year"]).zfill(4)
        month = str(row["month"]).zfill(2)
        northdeg = str(row["northdeg"]).zfill(3)
        lat, lon = str(row["lat"]), str(row["lon"])
        name = (
            city
            + "_"
            + pl_id
            + "_"
            + year
            + "_"
            + month
            + "_"
            + northdeg
            + "_"
            + lat
            + "_"
            + lon
            + "_"
            + panoid
            + ".jpg"
        )
        return name

    @staticmethod
    def get_img_name_from_columns(row):
        """Build a GSV filename before place_id becomes the dataframe index."""
        city = row["city_id"]
        pl_id = str(int(row["place_id"]) % 10**5).zfill(7)
        panoid = row["panoid"]
        year = str(row["year"]).zfill(4)
        month = str(row["month"]).zfill(2)
        northdeg = str(row["northdeg"]).zfill(3)
        lat, lon = str(row["lat"]), str(row["lon"])
        return (
            city
            + "_"
            + pl_id
            + "_"
            + year
            + "_"
            + month
            + "_"
            + northdeg
            + "_"
            + lat
            + "_"
            + lon
            + "_"
            + panoid
            + ".jpg"
        )
