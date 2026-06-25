import os
from typing import Literal

import pandas as pd
import numpy as np
from torch.utils.data.dataset import Dataset
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader

TRANSFORMS = {
    'train': [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ],
    "val": [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ],
    'test': [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
}

SPLIT_MAPPINGS = {
    "train": 0,
    "val": 1,
    "test": 2
}


def get_isic(
        data_path: str,
        split: Literal["train", "val", "test"] = "train",
        preprocessing=True
) -> Dataset:
    if split not in TRANSFORMS:
        raise ValueError(f"Invalid split name: {split}")

    transform = TRANSFORMS[split]

    if not preprocessing:
        transform = transforms.Compose(
            [t for t in transform if not isinstance(t, transforms.Normalize)]
        )
    else:
        transform = transforms.Compose(transform)

    return ISICDataset(data_path, split, transform)


class ISICDataset(Dataset):
    def __init__(
            self,
            data_path,
            split,
            transform,
            metadata_filename="metadata_train_test_split.csv"
    ):
        if split not in SPLIT_MAPPINGS:
            raise ValueError(f"Invalid split name: {split}")

        split_id = SPLIT_MAPPINGS[split]
        metadata_path = os.path.join(data_path, metadata_filename)

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        metadata_df = pd.read_csv(metadata_path)
        required_columns = {"split", "benign_malignant", "patches", "isic_id"}
        missing_columns = required_columns.difference(metadata_df.columns)
        if missing_columns:
            raise ValueError(f"Metadata file is missing required columns: {sorted(missing_columns)}")

        self.metadata_df = metadata_df[metadata_df["split"] == split_id].copy()
        self.data_path = data_path
        self.transform = transform

        self.y_array = np.asarray(
            self.metadata_df["benign_malignant"].to_numpy(copy=True), dtype=np.int64
        )
        self.p_array = np.asarray(
            self.metadata_df["patches"].to_numpy(copy=True), dtype=np.int64
        )
        self.n_classes = int(np.unique(self.y_array).size)
        self.confounder_array = self.p_array.copy()

        self.n_places = int(np.unique(self.confounder_array).size)
        self.group_array = (self.y_array * self.n_places + self.confounder_array).astype("int")
        self.n_groups = self.n_classes * self.n_places
        self.group_counts = (
            torch.arange(self.n_groups).unsqueeze(1) == torch.from_numpy(self.group_array)
        ).sum(1).float()
        print(self.metadata_df.value_counts(["benign_malignant", "patches"]))
        self.y_counts = (
            torch.arange(self.n_classes).unsqueeze(1) == torch.from_numpy(self.y_array)
        ).sum(1).float()
        self.p_counts = (
            torch.arange(self.n_places).unsqueeze(1) == torch.from_numpy(self.p_array)
        ).sum(1).float()
        self.filename_array = self.metadata_df["isic_id"].astype(str).to_numpy(copy=True)
        self.preprocessing = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.targets = torch.tensor(self.y_array, dtype=torch.long)
        self.split_array = self.metadata_df["split"].to_numpy(copy=True)

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        y = self.y_array[idx]
        g = self.group_array[idx]
        p = self.confounder_array[idx]
        filename = str(self.filename_array[idx])

        img_path = os.path.join(self.data_path, filename)
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, y, g, p, idx

def get_transform(target_resolution, train, augment_data):
    scale = 256.0 / 224.0

    if (not train) or (not augment_data):
        # Resizes the image to a slightly larger square then crops the center.
        transform = transforms.Compose([
            transforms.Resize((int(target_resolution[0]*scale), int(target_resolution[1]*scale))),
            transforms.CenterCrop(target_resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(
                target_resolution,
                scale=(0.7, 1.0),
                ratio=(0.75, 1.3333333333333333)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transform


def get_loader(data, train, sampler, **kwargs):
    if not train: # Validation or testing
        shuffle = False
        sampler = sampler
    else: # Training
        sampler = sampler
        if sampler is not None:
            shuffle = False
        else:
            shuffle = True
    print('data len: ',len(data))
    loader = DataLoader(
        data,
        shuffle=shuffle,
        sampler=sampler,
        **kwargs)
    return loader
