from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from skin_disease.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_DIR,
    SUPPLEMENTAL_CSV,
)


def load_metadata(csv_path: Path = SUPPLEMENTAL_CSV, images_dir: Path = IMAGES_DIR) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["image_path"] = df["isic_id"].map(lambda isic_id: images_dir / f"{isic_id}.jpg")
    return df


def prepare_binary_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    val_fold: int = 0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build patient-grouped train/val/test splits for benign (0) vs malignant (1).

    Indeterminate rows (actinic keratosis, n=58) are excluded for the initial binary baseline.
    The official `split == "test"` set is kept strictly untouched for final evaluation.
    """
    binary_df = df[df["malignancy"].isin(["benign", "malignant"])].copy()
    binary_df["target"] = (binary_df["malignancy"] == "malignant").astype(int)

    train_pool = binary_df[binary_df["split"] == "train"].reset_index(drop=True)
    test_df = binary_df[binary_df["split"] == "test"].reset_index(drop=True)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(
        splitter.split(train_pool, train_pool["target"], groups=train_pool["study_patient_id"])
    )
    train_idx, val_idx = folds[val_fold]

    train_df = train_pool.iloc[train_idx].reset_index(drop=True)
    val_df = train_pool.iloc[val_idx].reset_index(drop=True)

    # Guard against patient leakage between train and validation sets.
    overlap = set(train_df["study_patient_id"]) & set(val_df["study_patient_id"])
    if overlap:
        raise RuntimeError(f"Patient leakage detected across train/val: {len(overlap)} patients")

    return train_df, val_df, test_df


def build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=45),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class SkinLesionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
        self.image_paths = df["image_path"].tolist()
        self.targets = df["target"].astype("float32").tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.targets[idx], dtype=torch.float32)
        return image, label
