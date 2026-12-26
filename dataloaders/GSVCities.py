# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
from torchvision import transforms as T
from dataloaders.train.GSVCitiesDataset import GSVCitiesDataset

IMAGENET_MEAN_STD = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

TRAIN_CITIES = [
    "Bangkok",
    "BuenosAires",
    "LosAngeles",
    "MexicoCity",
    "OSL",  # refers to Oslo
    "Rome",
    "Barcelona",
    "Chicago",
    "Madrid",
    "Miami",
    "Phoenix",
    "TRT",  # refers to Toronto
    "Boston",
    "Lisbon",
    "Medellin",
    "Minneapolis",
    "PRG",  # refers to Prague
    "WashingtonDC",
    "Brussels",
    "London",
    "Melbourne",
    "Osaka",
    "PRS",  # refers to Paris
]


def get_GSVCities(
    resize,
    base_path=None,
    subset_file=None,
    img_per_place=4,
    min_img_per_place=4,
    random_sample_from_each_place=False,
    photometric_augment=False,
    cities=None,
):
    # image_size=(224, 224)     #image size for GSV-Cities
    image_size = resize  # image size for GSV-Cities
    cities = TRAIN_CITIES if cities is None else cities
    mean_std = IMAGENET_MEAN_STD

    mean_dataset = mean_std["mean"]
    std_dataset = mean_std["std"]
    transform_steps = [
        T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
    ]
    if photometric_augment:
        # Offline SAM 3 masks are spatially aligned with the source image,
        # so use appearance-only augmentation here (no crop/flip/rotation).
        transform_steps.extend(
            [
                T.RandomApply(
                    [
                        T.ColorJitter(
                            brightness=0.4,
                            contrast=0.4,
                            saturation=0.2,
                            hue=0.1,
                        )
                    ],
                    p=0.8,
                ),
                T.RandomGrayscale(p=0.1),
            ]
        )
    transform_steps.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=mean_dataset, std=std_dataset),
        ]
    )
    train_transform = T.Compose(transform_steps)

    train_dataset = GSVCitiesDataset(
        cities=cities,
        img_per_place=img_per_place,
        min_img_per_place=min_img_per_place,
        random_sample_from_each_place=random_sample_from_each_place,
        transform=train_transform,
        base_path=base_path if base_path is not None else None,
        subset_file=subset_file,
    )
    return train_dataset
