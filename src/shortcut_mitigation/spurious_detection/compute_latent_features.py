import os
import numpy as np
from tqdm import tqdm
from typing import Literal

from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.helper import load_maximization, get_layer_names
from crp.visualization import FeatureVisualization

from zennit.core import Composite

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from argparse import ArgumentParser

from shortcut_mitigation.dataset.isic import get_isic
from shortcut_mitigation.timm_resnet import get_resnet50
from shortcut_mitigation.helper import load_config, InspectionLayer, ISICDatasetAdapter

def parse_args():
    parser = ArgumentParser(description='Compute relevances and activations')
    parser.add_argument('--config_file', type=str,
                        default="configs/resnet50.yaml")
    parser.add_argument('--split', type=str, default="train")
    parser.add_argument('--layer_name', type=str, default="fc")
    return parser.parse_args()

def main(
    model_name: str,
    ckpt_path: str,
    dataset_name: str,
    data_path: str,
    split: Literal["train", "val", "test"],
    batch_size: int,
    layer_name: str,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = get_isic(
        data_path=data_path,
        split=split,
        preprocessing=True
    )

    dataset = ISICDatasetAdapter(dataset)

    model = get_resnet50(
        model_name=model_name,
        ckpt_path=ckpt_path,
        num_classes=2
    )
    model = model.to(device)
    model.eval()

    layer_names = get_layer_names(model, [InspectionLayer, torch.nn.Linear])
    cc = ChannelConcept()
    layer_map = {
        layer: cc
        for layer in layer_names
    }
    attribution = CondAttribution(model)

    dir_name = "outputs/crp_files"

    os.makedirs(dir_name, exist_ok=True)

    fv = FeatureVisualization(
        attribution,
        dataset,
        layer_map,
        preprocess_fn=dataset.preprocessing,
        path=dir_name + f"/{model_name}_{dataset_name}_{split}",
        max_target="max",
        abs_norm=False
    )

    grad_composite = Composite()

    prev_layer = layer_names[layer_names.index(layer_name) - 1]
    print("Layer name: ", layer_name)
    print("Prev layer name: ", prev_layer)
    print("FV Act Max Path:", fv.ActMax.PATH)

    d_c_sorted, a, rf_c_sorted = load_maximization(fv.ActMax.PATH, layer_name)

    d_c_sorted = d_c_sorted[:, :]
    num_neurons = d_c_sorted.shape[1]

    print("d_c_sorted head: ", d_c_sorted[0:10, :])

    max_activations = []
    mean_activations = []
    cond_relevances_1 = []
    cond_relevances_2 = []

    for i, neuron in enumerate(tqdm(np.arange(0, num_neurons))):

        max_activations.append([])
        mean_activations.append([])
        cond_relevances_1.append([])
        cond_relevances_2.append([])

        most_act_sample_ids = d_c_sorted[:, neuron]
        dataset_subset = torch.utils.data.Subset(dataset, most_act_sample_ids.flatten())
        dataloader = DataLoader(dataset_subset, batch_size=batch_size, shuffle=False, num_workers=8)

        for x, _ in dataloader:
            x = x.to(device).requires_grad_()

            attr = attribution(x.requires_grad_(),
                               [{layer_name: neuron}],
                               grad_composite,
                               record_layer=layer_names,
                               start_layer=layer_name,
                               init_rel=lambda act: act.clamp(min=0))

            lower_gradient = attr.relevances[prev_layer].detach().cpu()
            lower_activations = attr.activations[prev_layer].detach().cpu()

            lower_relevance = lower_gradient * lower_activations.detach().cpu()
            cond_relevances_1[i].append(cc.attribute(lower_relevance, abs_norm=True))
            #print('con rel: ', cond_relevances_1[i], len(cond_relevances_1[i]), cond_relevances_1[i][-1].shape)

            if layer_name == 'fc':
                max_activations[i].append(attr.activations[prev_layer].detach().cpu().clamp(min=0).amax((2, 3)))
                mean_activations[i].append(attr.activations[prev_layer].detach().cpu().clamp(min=0).mean((2, 3)))
            else:
                #print(attr.activations[layer_name].shape)
                max_activations[i].append(attr.activations[layer_name].detach().cpu().clamp(min=0).amax(dim=1)) #(2, 3)
                #print(max_activations[i][-1])
                mean_activations[i].append(attr.activations[layer_name].detach().cpu().clamp(min=0).mean(dim=1))


        max_activations[i] = torch.cat(max_activations[i], dim=0)
        mean_activations[i] = torch.cat(mean_activations[i], dim=0)
        cond_relevances_1[i] = torch.cat(cond_relevances_1[i], dim=0)

    max_activations = torch.stack(max_activations)
    mean_activations = torch.stack(mean_activations)
    cond_relevances_1 = torch.stack(cond_relevances_1)

    path = f"outputs/global_features/{dataset_name}/{model_name}"
    os.makedirs(path, exist_ok=True)

    save_file({
        "max_act": max_activations,
        "mean_act": mean_activations,
        "cond_rel": cond_relevances_1,
    },
        f"{path}/latent_features_{layer_name}_{split}.safetensors")


if __name__ == "__main__":
    args = parse_args()

    config = load_config(args.config_file)

    model_name = config["model_name"]
    dataset_name = config["dataset_name"]
    BATCH_SIZE = 40
    data_path = config["data_path"]
    ckpt_path = config["ckpt_path"]
    split = args.split
    layer_name = args.layer_name

    main(
        model_name,
        ckpt_path,
        dataset_name,
        data_path,
        split,
        BATCH_SIZE,
        layer_name,
    )