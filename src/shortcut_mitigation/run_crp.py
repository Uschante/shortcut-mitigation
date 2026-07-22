import os, torch
from argparse import ArgumentParser

from shortcut_mitigation.helper import load_config, InspectionLayer
from shortcut_mitigation.dataset.isic import get_isic
from shortcut_mitigation.timm_resnet import get_resnet50
from shortcut_mitigation.lrp_canonizers import ResNetCanonizer

from crp.helper import get_layer_names
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.visualization import FeatureVisualization
from zennit.composites import EpsilonPlus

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

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    return parser.parse_args()

def main(
        model_name: str,
        ckpt_path: str,
        dataset_name: str,
        data_path: str,
        batch_size: int
    ):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = get_isic(
        data_path=data_path,
        split="train",
        preprocessing=False
    )

    dataset = ISICDatasetAdapter(dataset)

    model = get_resnet50(
        model_name=model_name,
        ckpt_path=ckpt_path,
        num_classes=2
    )
    model = model.to(device)

    layer_names = get_layer_names(model, [InspectionLayer, torch.nn.Linear])

    composite = EpsilonPlus(canonizers=[ResNetCanonizer()])
    cc = ChannelConcept()
    layer_map = {
        layer: cc
        for layer in layer_names
    }
    attribution = CondAttribution(model)

    dir_name = "crp_files"

    os.makedirs(dir_name, exist_ok=True)

    fv = FeatureVisualization(
        attribution,
        dataset,
        layer_map,
        preprocess_fn=dataset.preprocessing,
        path=dir_name + f"/{model_name}_{dataset_name}_train",
        max_target="max",
        abs_norm=False
    )

    dataset_len = len(dataset)
    fv.ActMax.SAMPLE_SIZE = dataset_len
    fv.run(
        composite,
        0,
        dataset_len,
        batch_size=batch_size
    )


if __name__ == "__main__":
    args = parse_args()

    config = load_config(args.config_file) 

    model_name = config["model_name"]
    dataset_name = config["dataset_name"]
    data_path = config["data_path"]
    ckpt_path = config["ckpt_path"]

    batch_size = config.get("batch_size", 64)

    main(
        model_name,
        ckpt_path,
        dataset_name,
        data_path,
        batch_size,
    )