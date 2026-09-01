"""
ISIC SCORE training: CE + (GradientxActivation) LRP block3 penalty on only spurious-specialized neurons
for different Preference Score Thresholds

How selective can the suppression become while maintaining SCORE-level shortcut mitigation?
"""

import os, random, argparse, gc
import numpy as np
from collections import defaultdict
from functools import partial
from typing import Optional, List, Dict

import torch
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset

from PIL import Image

from shortcut_mitigation.dataset.isic import get_isic, get_transform, get_loader, ISICDataset
from shortcut_mitigation.timm_resnet import get_resnet50, forward_features_
from shortcut_mitigation.helper import InspectionLayer, load_config, ISICDatasetAdapter
from shortcut_mitigation.train_baseline import evaluate

from crp.attribution import CondAttribution
from crp.helper import get_layer_names
from zennit.core import Composite

def parse_args():
    parser = argparse.ArgumentParser(description="ISIC Score with the suppression of only the spurious-specialized neurons")
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--samples_per_class", type=int, default=250)
    parser.add_argument("--save_path", type=str, default="models/SCORE/")
    parser.add_argument("--seed", type=int, default=5555)
    parser.add_argument("--data_path_org", type=str, required=True)
    parser.add_argument("--data_path_masks_spur", type=str, required=True)
    parser.add_argument("--data_path_masks_core", type=str, required=True)
    parser.add_argument("--batch_size_fine_tuning", type=int, default=64)
    parser.add_argument("--epochs_total", type=int, default=45)
    parser.add_argument("--epochs_regularization", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--best_wga", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--preference_thresholds", type=float, nargs="+", required=True)

    return parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed) 

def get_batch_positive_samples(
    data_path_orig: str,
    data_path_masks: str,
):


    org_dataset = get_isic(
        data_path=data_path_orig,
        split="train",
        preprocessing=True
    )

    masks_dataset = get_isic(
        data_path=data_path_masks,
        split="train",
        preprocessing=True
    )

    len_origs = len(org_dataset)
    len_masks = len(masks_dataset)

    assert len_origs == len_masks

    orig_loader = DataLoader(
        ISICDatasetAdapter(org_dataset),
        batch_size=len_origs,
        shuffle=False
    )

    mask_loader = DataLoader(
        ISICDatasetAdapter(masks_dataset),
        batch_size=len_masks,
        shuffle=False
    )

    # Each loader must yield exactly one batch
    assert len(orig_loader) == 1, "Expected a single batch"
    assert len(mask_loader) == 1, "Expected a single batch"

    batch_origs, _ = next(iter(orig_loader))
    batch_masks, _ = next(iter(mask_loader))

    return batch_origs, batch_masks

def balance_dataset(
    dataset: Dataset,
    n_per_class: int,
    seed: int
):
    """
    Sample a class-balanced subset of indices from a dataset.

    Groups all sample indices in `dataset` by their class label, then
    randomly selects `n_per_class` indices per class (without replacement),
    using a seeded RNG for reproducibility.

    Parameters
    ----------
    dataset : object
        Dataset object with a `y_array` attribute (array-like) containing
        the class label for each sample.
    n_per_class : int
        Number of indices to sample per class. Must be no greater than the
        smallest class size, or sampling will fail.
    seed : int, optional
        Seed for the random number generator, ensuring reproducible
        sampling across runs (default: 5555).

    Returns
    -------
    list of int
        A list of dataset indices, containing exactly `n_per_class`
        randomly selected indices for each class.

    Raises
    ------
    ValueError
        If any class has fewer than `n_per_class` samples.
    """
    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    for i, y in enumerate(dataset.y_array):
        by_class[int(y)].append(i)

    idxs = []
    for ys in by_class.values():
        idxs.extend(rng.choice(ys, size=n_per_class, replace=False))
    return idxs

def get_y_p(g, n_places):
    """Decode a combined group index g into its class label y and place label p."""
    y = g // n_places
    p = g % n_places
    return y, p

def bn_running_stats(model):
    """Snapshot of BN running means for the drift assertion"""
    return {
        name: module.running_mean.detach().clone()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.running_mean is not None
    }

def max_bn_drift(model, snapshot):
    diffs = [
        (module.running_mean - snapshot[name]).abs().max().item()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.running_mean is not None
    ]
    return max(diffs) if diffs else 0.0

def freeze_bn(model):
    """Keep all BatchNorm layers in eval mode.

    Two reasons this matters here:
      1. The regularizer runs extra forward passes over masked (mostly black)
         images. In train mode those batches would overwrite running_mean /
         running_var with statistics that are far from natural-image ones.
      2. Activations f^l(x) entering the penalty and those entering the CE term
         are then normalized with the *same* statistics, so Eq. 5 does not mix
         batch-statistics and running-statistics normalization.
    Gradients are unaffected: .eval() only switches which statistics BN
    normalizes with and stops the running-stat update.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    return model

def get_spurious_spec_neurons(
    rel_masks_spur,
    rel_masks_core,
    epsilon=1e-6,
    preference_threshold=0.33
):
    avg_rel_spur = rel_masks_spur.mean(dim=(0, 2, 3))
    avg_rel_core = rel_masks_core.mean(dim=(0, 2, 3))

    avg_rel_spur_norm = avg_rel_spur / (avg_rel_spur.sum() + epsilon)
    avg_rel_core_norm = avg_rel_core / (avg_rel_core.sum() + epsilon)

    preference_scores = (
        (avg_rel_spur_norm - avg_rel_core_norm)
        /
        (avg_rel_spur_norm + avg_rel_core_norm + epsilon)
    )

    spur_spec_neurons = torch.where(
        preference_scores > preference_threshold
    )[0]

    return spur_spec_neurons

def calculate_rel_masks(
    model,
    attribution,
    grad_composite,
    batch_pos_masks,
    device,
    condition: Optional[List[Dict]] = None,
    record_layer: Optional[str] = None,
) -> torch.Tensor:
    """ReLU(rel*act) at block_3 over spurious- or core-positive mask images."""
    if condition is None:
        condition = [{"y": 0}]
    if record_layer is None:
        record_layer = "block_3"

    batch_pos_masks = batch_pos_masks.to(device).requires_grad_()

    _ = model(batch_pos_masks)
    attr = attribution(
        batch_pos_masks,
        condition,
        grad_composite,
        record_layer=[record_layer],
        init_rel=lambda act: act.clamp(min=0),
    )

    rel_masks= torch.relu(
        attr.relevances[record_layer] * attr.activations[record_layer]
    )

    return rel_masks

def calculate_selected_loss(
    model,
    device,
    pos_samples: torch.Tensor,
    rel_masks: torch.Tensor,
    spec_neurons: torch.Tensor,
):
    """Calculate the loss for spurious- or core-positive samples"""
    pos_samples = pos_samples.to(device)
    forward = forward_features_(model, pos_samples)    
    selected_loss = (
        forward[:, spec_neurons, :, :] *
        rel_masks[:, spec_neurons, :, :]
    ).abs().sum()

    return selected_loss

def calculate_regularization_value(
    model,
    device,
    y,
    x,
    batch_pos_masks_spur,
    batch_pos_masks_core,
    batch_pos_origs_spur,
    attribution,
    grad_composite,
    preference_threshold
):

    rel_masks_spur = calculate_rel_masks(
        model,
        attribution,
        grad_composite,
        batch_pos_masks_spur,
        device
    )

    rel_masks_core = calculate_rel_masks(
        model,
        attribution,
        grad_composite,
        batch_pos_masks_core,
        device
    )

    spur_spec_neurons = get_spurious_spec_neurons(
        rel_masks_spur,
        rel_masks_core,
        preference_threshold=preference_threshold
    )
    n_spur_spec_neurons = len(spur_spec_neurons)

    selected_loss_pos_samples = calculate_selected_loss(
        model,
        device,
        batch_pos_origs_spur,
        rel_masks_spur,
        spur_spec_neurons,
    )

    # Penalize training images belonging to class 0
    # via the average relevance mask
    avg_rel_mask_spur = rel_masks_spur.mean(dim=0, keepdim=True)

    mask = y == 0
    if mask.any():
        x_class_0 = x[mask].detach().clone().requires_grad_()

        selected_loss_train_pool = calculate_selected_loss(
            model,
            device,
            x_class_0,
            avg_rel_mask_spur,
            spur_spec_neurons,
        )
    else:
        selected_loss_train_pool = torch.tensor(0.0, device=device)

    del avg_rel_mask_spur
    return {
        "regularization term value": selected_loss_pos_samples + selected_loss_train_pool, 
        "number of spurious-specialized neurons": n_spur_spec_neurons,
    }


def main(
    model_name: str,
    ckpt_path: str,
    data_path: str,
    save_path: str,
    seed: int,
    data_path_org: str,
    data_path_masks_spur: str,
    data_path_masks_core: str,
    alpha: float,
    batch_size_fine_tuning: int,
    epochs_total: int,
    epochs_regularization: int,
    lr: float,
    best_wga: float,
    samples_per_class: int,
    num_workers: int,
    preference_threshold: float,
):
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    batch_pos_origs_spur, batch_pos_masks_spur = get_batch_positive_samples(
        data_path_org,
        data_path_masks_spur,
    )

    batch_pos_origs_core, batch_pos_masks_core = get_batch_positive_samples(
        data_path_org,
        data_path_masks_core,
    )

    train_transform = get_transform(
        target_resolution=(224, 224),
        train=True,
        augment_data=True,
    )
    test_transform = get_transform(
        target_resolution=(224, 224),
        train=False,
        augment_data=False,
    )

    trainset = ISICDataset(data_path, split="train", transform=train_transform)
    valset = ISICDataset(data_path, split="val", transform=test_transform)
    testset = ISICDataset(data_path, split="test", transform=test_transform)

    idxs = balance_dataset(trainset, samples_per_class, seed=seed)
    print(f"Train dataset size: {len(idxs)}")
    # Why concatenate train and val?
    trainset_concat = ConcatDataset([Subset(trainset, idxs), valset])

    loader_kwargs = {
        "sampler": None,
        "batch_size": batch_size_fine_tuning,
        "num_workers": num_workers,
        "pin_memory": True
    }

    # Why use only train and test? Why not val as well?
    train_loader = get_loader(
        trainset_concat,
        train=True,
        **loader_kwargs
    )
    test_loader = get_loader(
        testset,
        train=False,
        **loader_kwargs
    )

    # # Creates get_yp(g), a version of get_y_p with n_places pre-filled from the dataset.
    get_yp = partial(get_y_p, n_places=trainset.n_places)

    model = get_resnet50(
        model_name=model_name,
        ckpt_path=ckpt_path,
        num_classes=2
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    attribution = CondAttribution(model, no_param_grad=False)
    grad_composite = Composite()
    layer_names = get_layer_names(
        model,
        [InspectionLayer, torch.nn.Linear]
    )

    bn_snapshot = bn_running_stats(model)
    best_wga = best_wga

    save_path = (
            save_path + 
            f"10_preference_threshold_sweep_{preference_threshold}_threshold.pt"
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print("==============================")
    print(f"PREFERENCE SCORE THRESHOLD: {preference_threshold}")
 
    for epoch in range(epochs_total):
        model.train()
        freeze_bn(model)

        run_loss = 0.0
        run_ce = 0.0
        run_regularization_term_value = 0
        run_n_spur_neurons = 0


        for x, y, *_ in train_loader:
            x = x.to(device).requires_grad_()
            y = y.to(device)

            regularization_term_value = torch.tensor(0.0, device=device)

            outputs = model(x)
            loss = criterion(outputs, y)

            if epoch < epochs_regularization:

                calc_result_dict = calculate_regularization_value(
                    model,
                    device,
                    y,
                    x,
                    batch_pos_masks_spur,
                    batch_pos_masks_core,
                    batch_pos_origs_spur,
                    attribution,
                    grad_composite,
                    preference_threshold
                )

                regularization_term_value = calc_result_dict["regularization term value"]
                run_n_spur_neurons += calc_result_dict["number of spurious-specialized neurons"]
        
                total = (
                    loss 
                    + alpha * regularization_term_value
                )
            else:
                total = loss
        
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        
            run_loss += total.item()
            run_ce += loss.item()
            run_regularization_term_value += regularization_term_value.item()

        drift = max_bn_drift(model, bn_snapshot)
        assert drift == 0.0, f"BN running stats moved by {drift}; freeze_bn failed"

        n_batches = len(train_loader)

        print("===============================")
        print(f"Epoch: {epoch + 1}, Loss: {run_loss / n_batches}, CE Loss: {run_ce / n_batches}")
        if epoch < epochs_regularization:
            print(f"Regularizer Term Value: {run_regularization_term_value / n_batches}")
            print(f"Average number of selected spurious-specialized neurons per batch: {run_n_spur_neurons / n_batches}")

        metrics = evaluate(model, test_loader, device, get_yp)

        for key, item in metrics.items():
            print(f"{key}: {item:.3f}")
        if metrics["worst_accuracy"] > best_wga:
            best_wga = metrics["worst_accuracy"]
            torch.save(model.state_dict(), save_path)
            
    print(f"Best worst_group accuracy: {best_wga:.3f}")
    print("Training complete")

if __name__ == "__main__":
    args = parse_args()

    config = load_config(args.config_file) 

    model_name = config["model_name"]
    data_path = config["data_path"]
    ckpt_path = config["ckpt_path"]

    for preference_threshold in args.preference_thresholds:
        main(
            model_name,
            ckpt_path,
            data_path,
            args.save_path,
            args.seed,
            args.data_path_org,
            args.data_path_masks_spur,
            args.data_path_masks_core,
            args.alpha,
            args.batch_size_fine_tuning,
            args.epochs_total,
            args.epochs_regularization,
            args.lr,
            args.best_wga,
            args.samples_per_class,
            args.num_workers,
            preference_threshold,
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()