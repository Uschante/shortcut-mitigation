import os
import torch
import yaml
from crp.helper import get_layer_names
from typing import List, Dict


def load_config(config_path: str):
    with open(config_path, "r") as stream:
        config = yaml.safe_load(stream)
    return config


def get_resnet50_inspection_layer_names(
        resnet50_model: torch.nn.Module
) -> List[str]:
    """
    Get inspection layer names of a resnet50 model
    """

    # Extract names for Inspection Layers
    return get_layer_names(
        resnet50_model,
        [InspectionLayer]
    )

class InspectionLayer(torch.nn.Module):

    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return x


class ISICDatasetAdapter(torch.utils.data.Dataset):
    """
    A CRP Dataset adapter for ISICDataset that returns only an image and a label as items
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.preprocessing = dataset.preprocessing
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        sample = self.dataset[index]

        image = sample[0]
        target = sample[1]

        return image, target
    
    def __getattr__(self, name):
        return getattr(self.dataset, name)