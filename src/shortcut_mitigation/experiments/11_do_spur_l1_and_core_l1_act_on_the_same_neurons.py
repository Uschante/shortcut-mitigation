"""
ISIC SCORE training: CE + (GradientxActivation) LRP block3 penalty on spurious-positive samples.

The combined objective may be ineffective because the two terms act on many of the same neurons,
pushing shared prepresentations in opposing directions.
"""

import os, random, argparse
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
    parser = argparse.ArgumentParser(description="Combined Loss with neuron-type contribution analysis")
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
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
    parser.add_argument("--best_wga", type=float, default=0.65)
    parser.add_argument("--num_workers", type=int, default=4)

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

def get_spec_neurons(
    rel_masks_spur,
    rel_masks_core,
    epsilon=1e-6,
    relevance_threshold=1e-12,
    preference_score_threshold=0.33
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

    relevant_mask = (avg_rel_spur > relevance_threshold) | (avg_rel_core > relevance_threshold)

    spur_mask = (
        relevant_mask
        & (preference_scores > preference_score_threshold)
    )

    core_mask = (
        relevant_mask
        & (preference_scores < -preference_score_threshold)
    )

    mixed_mask = (
        relevant_mask
        & ~(spur_mask | core_mask)
    )

    irrelevant_mask = ~relevant_mask

    spur_spec_neurons = torch.where(spur_mask)[0]
    core_spec_neurons = torch.where(core_mask)[0]
    mixed_spec_neurons = torch.where(mixed_mask)[0]
    irrelevant_neurons = torch.where(irrelevant_mask)[0]

    return spur_spec_neurons, core_spec_neurons, mixed_spec_neurons, irrelevant_neurons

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

def calculate_loss_contributions(
    model,
    device,
    pos_samples: torch.Tensor,
    rel_masks: torch.Tensor,
    spur_spec_neurons: torch.Tensor,
    core_spec_neurons: torch.Tensor,
    mixed_spec_neurons: torch.Tensor,
    irrelevant_neurons: torch.Tensor,
):
    """Calculate regularization loss and contribution of each neuron type."""
    pos_samples = pos_samples.to(device)
    forward = forward_features_(model, pos_samples)

    suppressed_activations = forward * rel_masks
    per_neuron_contribution = suppressed_activations.abs().sum(dim=(0, 2, 3))

    selected_loss_total = suppressed_activations.abs().sum()
    selected_loss_spur = suppressed_activations[:, spur_spec_neurons, :, :].abs().sum()
    selected_loss_core = suppressed_activations[:, core_spec_neurons, :, :].abs().sum()
    selected_loss_mixed = suppressed_activations[:, mixed_spec_neurons, :, :].abs().sum()
    selected_loss_irrelevant_neurons = suppressed_activations[:, irrelevant_neurons, :, :].abs().sum()

    return (
        selected_loss_total,
        selected_loss_spur,
        selected_loss_core,
        selected_loss_mixed,
        selected_loss_irrelevant_neurons,
        per_neuron_contribution
    )

def calculate_regularization_value(
    model,
    device,
    y,
    x,
    rel_masks,
    batch_pos_origs,
    spur_spec_neurons,
    core_spec_neurons,
    mixed_spec_neurons,
    irrelevant_neurons,
):

    loss_total_pos_samples, loss_spur_pos_samples, loss_core_pos_samples, loss_mixed_pos_samples, loss_irrelevant_neurons_pos_samples, per_neuron_pos = calculate_loss_contributions(
        model,
        device,
        batch_pos_origs,
        rel_masks,
        spur_spec_neurons,
        core_spec_neurons,
        mixed_spec_neurons,
        irrelevant_neurons
    )

    contribution_sum = (
        loss_spur_pos_samples
        + loss_core_pos_samples
        + loss_mixed_pos_samples
        + loss_irrelevant_neurons_pos_samples
    )

    assert torch.allclose(
        loss_total_pos_samples,
        contribution_sum,
        rtol=1e-5,
        atol=1e-5,
    )

    # Penalize training images belonging to class 0
    # via the average relevance mask
    avg_rel_mask = rel_masks.mean(dim=0, keepdim=True)

    mask = y == 0
    if mask.any():
        x_class_0 = x[mask].detach().clone().requires_grad_()

        loss_total_train_pool, loss_spur_train_pool, loss_core_train_pool, loss_mixed_train_pool, loss_irrelevant_neurons_train_pool, per_neuron_train = calculate_loss_contributions(
            model,
            device,
            x_class_0,
            avg_rel_mask,
            spur_spec_neurons,
            core_spec_neurons,
            mixed_spec_neurons,
            irrelevant_neurons,
        )

        contribution_sum = (
            loss_spur_train_pool
            + loss_core_train_pool
            + loss_mixed_train_pool
            + loss_irrelevant_neurons_train_pool
        )

        assert torch.allclose(
            loss_total_train_pool,
            contribution_sum,
            rtol=1e-5,
            atol=1e-5,
        )
    else:
        loss_total_train_pool = torch.tensor(0.0, device=device)
        loss_spur_train_pool = torch.tensor(0.0, device=device)
        loss_core_train_pool = torch.tensor(0.0, device=device)
        loss_mixed_train_pool = torch.tensor(0.0, device=device)
        loss_irrelevant_neurons_train_pool = torch.tensor(0.0, device=device)
        per_neuron_train = torch.zeros_like(per_neuron_pos)

    del avg_rel_mask

    assert (
        len(spur_spec_neurons)
        + len(mixed_spec_neurons)
        + len(core_spec_neurons)
        + len(irrelevant_neurons)
        == rel_masks.shape[1]
    )
    
    return {
        "selected loss": loss_total_pos_samples + loss_total_train_pool,
        "spur contribution": loss_spur_pos_samples + loss_spur_train_pool,
        "core contribution": loss_core_pos_samples + loss_core_train_pool,
        "mixed contribution": loss_mixed_pos_samples + loss_mixed_train_pool,
        "irrelevant neurons contribution": loss_irrelevant_neurons_pos_samples + loss_irrelevant_neurons_train_pool,

        "per neuron contribution": per_neuron_pos + per_neuron_train,

        "n_spur": len(spur_spec_neurons),
        "n_core": len(core_spec_neurons),
        "n_mixed": len(mixed_spec_neurons),
        "n_irrelevant": len(irrelevant_neurons),
        "n_total": rel_masks.shape[1],
    }

def print_contribution_table(
    spur_contribution,
    core_contribution,
    mixed_contribution,
    irrelevant_contribution,
    total_contribution,
    spur_neuron_count,
    mixed_neuron_count,
    core_neuron_count,
    irrelevant_neuron_count,
    total_neuron_count,
    n_channels=2048,
    term_name="Regularizer"
):
    # ----- SCORE penalty fractions -----
    if total_contribution == 0:
        spur_fraction = 0.0
        mixed_fraction = 0.0
        core_fraction = 0.0
        irrelevant_fraction = 0.0
    else:
        spur_fraction = spur_contribution / total_contribution
        mixed_fraction = mixed_contribution / total_contribution
        core_fraction = core_contribution / total_contribution
        irrelevant_fraction = irrelevant_contribution / total_contribution

    # ----- Neuron statistics -----
    if total_neuron_count == 0:
        print("No neuron statistics available.")
        return

    n_analyzed_batches = total_neuron_count / n_channels

    avg_spur_neurons = spur_neuron_count / n_analyzed_batches
    avg_mixed_neurons = mixed_neuron_count / n_analyzed_batches
    avg_core_neurons = core_neuron_count / n_analyzed_batches
    avg_irrelevant_neurons = irrelevant_neuron_count / n_analyzed_batches

    spur_neuron_pct = 100 * spur_neuron_count / total_neuron_count
    mixed_neuron_pct = 100 * mixed_neuron_count / total_neuron_count
    core_neuron_pct = 100 * core_neuron_count / total_neuron_count
    irrelevant_neuron_pct = 100 * irrelevant_neuron_count / total_neuron_count

    spur_penalty_pct = 100 * spur_fraction
    mixed_penalty_pct = 100 * mixed_fraction
    core_penalty_pct = 100 * core_fraction
    irrelevant_penalty_pct = 100 * irrelevant_fraction

    print(
        f"{'Neuron type':<25}"
        f"{'Avg # neurons':>15}"
        f"{'% neurons':>12}"
        f"{term_name:>18}"
        f"{'% ' + term_name:>18}"
    )
    print("-" * 88)

    print(
        f"{'Spurious-specialized':<25}"
        f"{avg_spur_neurons:>15.1f}"
        f"{spur_neuron_pct:>11.1f}%"
        f"{spur_contribution:>18.6g}"
        f"{spur_penalty_pct:>17.1f}%"
    )

    print(
        f"{'Mixed':<25}"
        f"{avg_mixed_neurons:>15.1f}"
        f"{mixed_neuron_pct:>11.1f}%"
        f"{mixed_contribution:>18.6g}"
        f"{mixed_penalty_pct:>17.1f}%"
    )

    print(
        f"{'Core-specialized':<25}"
        f"{avg_core_neurons:>15.1f}"
        f"{core_neuron_pct:>11.1f}%"
        f"{core_contribution:>18.6g}"
        f"{core_penalty_pct:>17.1f}%"
    )

    print(
        f"{'Irrelevant':<25}"
        f"{avg_irrelevant_neurons:>15.1f}"
        f"{irrelevant_neuron_pct:>11.1f}%"
        f"{irrelevant_contribution:>18.6g}"
        f"{irrelevant_penalty_pct:>17.1f}%"
    )

    print("-" * 88)

    print(
        f"{'Total':<25}"
        f"{n_channels:>15}"
        f"{100:>11.1f}%"
        f"{total_contribution:>18.6g}"
        f"{(100.0 if total_contribution > 0 else 0.0):>17.1f}%"
    )

def top_contributing_neurons(values, fraction=0.90):
    if values.sum() == 0:
        return set()

    idx = torch.argsort(values, descending=True)
    sorted_values = values[idx]
    cumulative = torch.cumsum(sorted_values, dim=0) / sorted_values.sum()

    n = torch.searchsorted(
        cumulative,
        torch.tensor(fraction)
    ).item() + 1

    return set(idx[:n].tolist())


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
    beta: float,
    batch_size_fine_tuning: int,
    epochs_total: int,
    epochs_regularization: int,
    lr: float,
    best_wga: float,
    samples_per_class: int,
    num_workers: int,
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

    assert batch_pos_origs_spur.shape == batch_pos_origs_core.shape

    assert torch.allclose(
        batch_pos_origs_spur,
        batch_pos_origs_core,
    ), "Spurious/core positive sets are not aligned to the same original samples."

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
            "11_combined_spur_core_neuron_analysis.pt"
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)


    # Collect absolute SCORE-loss contribution 
    # of each neuron type for every batch

    # SPURIOUS TERM
    spur_contribution_spur_term = 0.0
    mixed_contribution_spur_term = 0.0
    core_contribution_spur_term = 0.0
    irrelevant_neurons_contribution_spur_term = 0.0
    total_contribution_spur_term = 0.0

    spur_neuron_count_spur_term = 0
    mixed_neuron_count_spur_term = 0
    core_neuron_count_spur_term = 0
    irrelevant_neuron_count_spur_term = 0
    total_neuron_count_spur_term = 0

    # CORE TERM
    spur_contribution_core_term = 0.0
    mixed_contribution_core_term = 0.0
    core_contribution_core_term = 0.0
    irrelevant_neurons_contribution_core_term = 0.0
    total_contribution_core_term = 0.0

    spur_neuron_count_core_term = 0
    mixed_neuron_count_core_term = 0
    core_neuron_count_core_term = 0
    irrelevant_neuron_count_core_term = 0
    total_neuron_count_core_term = 0
 
    for epoch in range(epochs_total):
        model.train()
        freeze_bn(model)

        run_loss = 0.0
        run_ce = 0.0
        run_regularization_spur = 0
        run_regularization_core = 0

        # Per-epoch contribution statistics

        # SPUR TERM
        epoch_spur_contribution_spur_term = 0.0
        epoch_mixed_contribution_spur_term = 0.0
        epoch_core_contribution_spur_term = 0.0
        epoch_irrelevant_neurons_contribution_spur_term = 0.0
        epoch_total_contribution_spur_term = 0.0

        epoch_spur_neuron_count_spur_term = 0
        epoch_mixed_neuron_count_spur_term = 0
        epoch_core_neuron_count_spur_term = 0
        epoch_irrelevant_neuron_count_spur_term = 0
        epoch_total_neuron_count_spur_term = 0

        # CORE TERM
        epoch_spur_contribution_core_term = 0.0
        epoch_mixed_contribution_core_term = 0.0
        epoch_core_contribution_core_term = 0.0
        epoch_irrelevant_neurons_contribution_core_term = 0.0
        epoch_total_contribution_core_term = 0.0

        epoch_spur_neuron_count_core_term = 0
        epoch_mixed_neuron_count_core_term = 0
        epoch_core_neuron_count_core_term = 0
        epoch_irrelevant_neuron_count_core_term = 0
        epoch_total_neuron_count_core_term = 0

        # contribution vectors
        epoch_per_neuron_spur = torch.zeros(2048)
        epoch_per_neuron_core = torch.zeros(2048)

        for x, y, *_ in train_loader:
            x = x.to(device).requires_grad_()
            y = y.to(device)

            regularization_term_value_spur = torch.tensor(0.0, device=device)
            regularization_term_value_core = torch.tensor(0.0, device=device)

            outputs = model(x)
            loss = criterion(outputs, y)

            if epoch < epochs_regularization:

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

                spur_spec_neurons, core_spec_neurons, mixed_spec_neurons, irrelevant_neurons = get_spec_neurons(
                    rel_masks_spur.detach(),
                    rel_masks_core.detach()
                )

                # SPUR TERM
                loss_dict_spur_term = calculate_regularization_value(
                    model,
                    device,
                    y,
                    x,
                    rel_masks_spur,
                    batch_pos_origs_spur,
                    spur_spec_neurons,
                    core_spec_neurons,
                    mixed_spec_neurons,
                    irrelevant_neurons,
                )

                epoch_total_contribution_spur_term += loss_dict_spur_term["selected loss"].item()
                epoch_spur_contribution_spur_term += loss_dict_spur_term["spur contribution"].item()
                epoch_core_contribution_spur_term += loss_dict_spur_term["core contribution"].item()
                epoch_mixed_contribution_spur_term += loss_dict_spur_term["mixed contribution"].item()
                epoch_irrelevant_neurons_contribution_spur_term += loss_dict_spur_term["irrelevant neurons contribution"].item()

                epoch_spur_neuron_count_spur_term += loss_dict_spur_term["n_spur"]
                epoch_mixed_neuron_count_spur_term += loss_dict_spur_term["n_mixed"]
                epoch_core_neuron_count_spur_term += loss_dict_spur_term["n_core"]
                epoch_irrelevant_neuron_count_spur_term += loss_dict_spur_term["n_irrelevant"]
                epoch_total_neuron_count_spur_term += loss_dict_spur_term["n_total"]

                regularization_term_value_spur = loss_dict_spur_term["selected loss"]
                total_contribution_spur_term += regularization_term_value_spur.item()
                spur_contribution_spur_term += loss_dict_spur_term["spur contribution"].item()
                core_contribution_spur_term += loss_dict_spur_term["core contribution"].item()
                mixed_contribution_spur_term += loss_dict_spur_term["mixed contribution"].item()
                irrelevant_neurons_contribution_spur_term += loss_dict_spur_term["irrelevant neurons contribution"].item()

                spur_neuron_count_spur_term += loss_dict_spur_term["n_spur"]
                mixed_neuron_count_spur_term += loss_dict_spur_term["n_mixed"]
                core_neuron_count_spur_term += loss_dict_spur_term["n_core"]
                irrelevant_neuron_count_spur_term += loss_dict_spur_term["n_irrelevant"]
                total_neuron_count_spur_term += loss_dict_spur_term["n_total"]

                # CORE TERM

                loss_dict_core_term = calculate_regularization_value(
                    model,
                    device,
                    y,
                    x,
                    rel_masks_core,
                    batch_pos_origs_core,
                    spur_spec_neurons,
                    core_spec_neurons,
                    mixed_spec_neurons,
                    irrelevant_neurons,
                )

                epoch_total_contribution_core_term += loss_dict_core_term["selected loss"].item()
                epoch_spur_contribution_core_term += loss_dict_core_term["spur contribution"].item()
                epoch_core_contribution_core_term += loss_dict_core_term["core contribution"].item()
                epoch_mixed_contribution_core_term += loss_dict_core_term["mixed contribution"].item()
                epoch_irrelevant_neurons_contribution_core_term += loss_dict_core_term["irrelevant neurons contribution"].item()

                epoch_spur_neuron_count_core_term += loss_dict_core_term["n_spur"]
                epoch_mixed_neuron_count_core_term += loss_dict_core_term["n_mixed"]
                epoch_core_neuron_count_core_term += loss_dict_core_term["n_core"]
                epoch_irrelevant_neuron_count_core_term += loss_dict_core_term["n_irrelevant"]
                epoch_total_neuron_count_core_term += loss_dict_core_term["n_total"]

                regularization_term_value_core = loss_dict_core_term["selected loss"]
                total_contribution_core_term += regularization_term_value_core.item()
                spur_contribution_core_term += loss_dict_core_term["spur contribution"].item()
                core_contribution_core_term += loss_dict_core_term["core contribution"].item()
                mixed_contribution_core_term += loss_dict_core_term["mixed contribution"].item()
                irrelevant_neurons_contribution_core_term += loss_dict_core_term["irrelevant neurons contribution"].item()

                spur_neuron_count_core_term += loss_dict_core_term["n_spur"]
                mixed_neuron_count_core_term += loss_dict_core_term["n_mixed"]
                core_neuron_count_core_term += loss_dict_core_term["n_core"]
                irrelevant_neuron_count_core_term += loss_dict_core_term["n_irrelevant"]
                total_neuron_count_core_term += loss_dict_core_term["n_total"]

                assert loss_dict_spur_term["n_spur"] == loss_dict_core_term["n_spur"]
                assert loss_dict_spur_term["n_core"] == loss_dict_core_term["n_core"]
                assert loss_dict_spur_term["n_mixed"] == loss_dict_core_term["n_mixed"]
                assert loss_dict_spur_term["n_irrelevant"] == loss_dict_core_term["n_irrelevant"]

                spur_vec = loss_dict_spur_term["per neuron contribution"].detach().cpu()
                core_vec = loss_dict_core_term["per neuron contribution"].detach().cpu()

                epoch_per_neuron_spur += spur_vec
                epoch_per_neuron_core += core_vec
                
                total = (
                    loss 
                    + alpha * regularization_term_value_spur
                    - beta * regularization_term_value_core
                )
            else:
                total = loss
        
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        
            run_loss += total.item()
            run_ce += loss.item()
            run_regularization_spur += regularization_term_value_spur.item()
            run_regularization_core += regularization_term_value_core.item()
            torch.cuda.empty_cache()

        drift = max_bn_drift(model, bn_snapshot)
        assert drift == 0.0, f"BN running stats moved by {drift}; freeze_bn failed"

        n_batches = len(train_loader)

        print("===============================")
        print(f"Epoch: {epoch + 1}, Loss: {run_loss / n_batches}, CE Loss: {run_ce / n_batches}")
        print(f"Spur-L1 Regularizer: {run_regularization_spur / n_batches}")
        print(f"Core-L1 Regularizer: {run_regularization_core / n_batches}")

        if epoch < epochs_regularization:

            spur_set = top_contributing_neurons(epoch_per_neuron_spur)
            core_set = top_contributing_neurons(epoch_per_neuron_core)

            shared = spur_set & core_set

            spur_overlap = len(shared) / len(spur_set) if spur_set else 0.0
            core_overlap = len(shared) / len(core_set) if core_set else 0.0
            union = spur_set | core_set
            jaccard = len(shared) / len(union) if union else 0.0


            print(f"Spur-L1 top neurons: {len(spur_set)}")
            print(f"Core-L1 top neurons: {len(core_set)}")
            print(f"Shared neurons: {len(shared)}")
            print(f"Spur overlap: {spur_overlap:.3f}")
            print(f"Core overlap: {core_overlap:.3f}")
            print(f"Jaccard: {jaccard:.3f}")

            print(f"\n=== NEURON TYPE CONTRIBUTION TO SPURIOUS REG TERM — EPOCH {epoch + 1} ===")

            print_contribution_table(
                epoch_spur_contribution_spur_term,
                epoch_core_contribution_spur_term,
                epoch_mixed_contribution_spur_term,
                epoch_irrelevant_neurons_contribution_spur_term,
                epoch_total_contribution_spur_term,
                epoch_spur_neuron_count_spur_term,
                epoch_mixed_neuron_count_spur_term,
                epoch_core_neuron_count_spur_term,
                epoch_irrelevant_neuron_count_spur_term,
                epoch_total_neuron_count_spur_term,
                term_name="Spur-L1"
            )

            print(f"\n=== NEURON TYPE CONTRIBUTION TO CORE REG TERM — EPOCH {epoch + 1} ===")

            print_contribution_table(
                epoch_spur_contribution_core_term,
                epoch_core_contribution_core_term,
                epoch_mixed_contribution_core_term,
                epoch_irrelevant_neurons_contribution_core_term,
                epoch_total_contribution_core_term,
                epoch_spur_neuron_count_core_term,
                epoch_mixed_neuron_count_core_term,
                epoch_core_neuron_count_core_term,
                epoch_irrelevant_neuron_count_core_term,
                epoch_total_neuron_count_core_term,
                term_name="Core-L1"
            )

        metrics = evaluate(model, test_loader, device, get_yp)

        for key, item in metrics.items():
            print(f"{key}: {item:.3f}")
        if metrics["worst_accuracy"] > best_wga:
            best_wga = metrics["worst_accuracy"]
            torch.save(model.state_dict(), save_path)

    print(f"Best worst_group accuracy: {best_wga:.3f}")
    print("\n=== OVERALL NEURON TYPE CONTRIBUTION TO SPURIOUS REG TERM ===")

    print_contribution_table(
        spur_contribution_spur_term,
        core_contribution_spur_term,
        mixed_contribution_spur_term,
        irrelevant_neurons_contribution_spur_term,
        total_contribution_spur_term,
        spur_neuron_count_spur_term,
        mixed_neuron_count_spur_term,
        core_neuron_count_spur_term,
        irrelevant_neuron_count_spur_term,
        total_neuron_count_spur_term,
        term_name="Spur-L1"
    )

    print("\n=== OVERALL NEURON TYPE CONTRIBUTION TO CORE REG TERM ===")

    print_contribution_table(
        spur_contribution_core_term,
        core_contribution_core_term,
        mixed_contribution_core_term,
        irrelevant_neurons_contribution_core_term,
        total_contribution_core_term,
        spur_neuron_count_core_term,
        mixed_neuron_count_core_term,
        core_neuron_count_core_term,
        irrelevant_neuron_count_core_term,
        total_neuron_count_core_term,
        term_name="Core-L1"
    )
    print("Training complete")

if __name__ == "__main__":
    args = parse_args()

    config = load_config(args.config_file) 

    model_name = config["model_name"]
    data_path = config["data_path"]
    ckpt_path = config["ckpt_path"]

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
        args.beta,
        args.batch_size_fine_tuning,
        args.epochs_total,
        args.epochs_regularization,
        args.lr,
        args.best_wga,
        args.samples_per_class,
        args.num_workers,
    )