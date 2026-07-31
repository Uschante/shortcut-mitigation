import os, torch
from argparse import ArgumentParser
from functools import partial

from shortcut_mitigation.helper import load_config, InspectionLayer, ISICDatasetAdapter
from shortcut_mitigation.dataset.isic import get_isic
from shortcut_mitigation.timm_resnet import get_resnet50
from shortcut_mitigation.lrp_canonizers import ResNetCanonizer
from shortcut_mitigation.plotting_utils import vis_opaque_img_border

from crp.helper import get_layer_names, load_maximization
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.visualization import FeatureVisualization
from zennit.composites import EpsilonPlus
from zennit.core import Composite

from safetensors import safe_open

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--n_ref_start", type=int, default=0, help="Start index for reference images")
    parser.add_argument("--n_refimgs", type=int, default=10, help="Start index for reference images")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save output masks")
    parser.add_argument("--mode", type=str, default="activation")
    return parser.parse_args()

def main(
        model_name: str,
        ckpt_path: str,
        dataset_name: str,
        data_path: str,
        save_dir: str,
        batch_size: int,
        mode: str,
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
    model.eval()

    layer_names = get_layer_names(model, [InspectionLayer, torch.nn.Linear])
    layer_name = "fc"

    composite = EpsilonPlus(canonizers=[ResNetCanonizer()])
    cc = ChannelConcept()
    layer_map = {
        layer: cc
        for layer in layer_names
    }
    attribution = CondAttribution(model)
    grad_composite = Composite()

    dir_name = "outputs/crp_files"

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
    if not os.listdir(fv.RelMax.PATH):
        fv.run(
        composite,
        0,
        dataset_len,
        batch_size=batch_size
    )
    d_c_sorted, a, rf_c_sorted = load_maximization(
        fv.ActMax.PATH,
        layer_name
    )

    tensors = {}
    path = f"outputs/global_features/{dataset_name}/{model_name}"

    with safe_open(f"{path}/latent_features_{layer_name}_train.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    embeddings = tensors["cond_rel"][:, n_ref_start : n_ref_end]

    # 0 means for benign, 1 means malignant 
    inds = torch.tensor(int(0))
    most_ids = d_c_sorted[n_ref_start:n_ref_end, inds.item()]
    filenames = dataset.filename_array[most_ids.flatten()]
    cluster_filenames = dataset.filename_array[most_ids.flatten()]

    ref_imgs = fv.get_max_reference([inds.item()], layer_name, mode, (n_ref_start, n_ref_end),
                                    composite=composite, rf=False, batch_size=n_refimgs,
                                    plot_fn=partial(vis_opaque_img_border, save_dir=save_dir, filename=cluster_filenames))

    # Define the output file path
    output_file = os.path.join(save_dir, "mask_filenames_ordering.txt")


    # Save the filenames to the text file
    with open(output_file, "w") as f:
        for name in filenames:
            f.write(f"{name}\n")


if __name__ == "__main__":
    args = parse_args()

    config = load_config(args.config_file) 

    model_name = config["model_name"]
    dataset_name = config["dataset_name"]
    data_path = config["data_path"]
    ckpt_path = config["ckpt_path"]

    n_refimgs = args.n_refimgs
    n_ref_start = args.n_ref_start
    n_ref_end = n_ref_start + 100

    save_dir = args.save_dir
    mode = args.mode

    batch_size = 100

    main(
        model_name,
        ckpt_path,
        dataset_name,
        data_path,
        save_dir,
        batch_size,
        mode
    )