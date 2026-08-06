"""
ISIC SCORE training: CE + LRP block3 penalty on spurious- and core-positive masks.

In this experiment, first `penalty_epochs` epochs the shortcut features learning is penalized. After that, next `encourage_epochs` epochs 
the core features learning is encouraged via both -L1-term and +L2-term to avoid the explosion in the value
"""

import os, random, argparse
import numpy as np
from collections import defaultdict
from functools import partial

import torch
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset

from PIL import Image

from shortcut_mitigation.dataset.isic import get_isic, get_transform, get_loader, ISICDataset
from shortcut_mitigation.timm_resnet import get_resnet50, forward_features_
from shortcut_mitigation.helper import InspectionLayer, load_config
from shortcut_mitigation.train_baseline import evaluate

from crp.attribution import CondAttribution
from crp.helper import get_layer_names
from zennit.core import Composite

def parse_args():
    parser = argparse.ArgumentParser(description="ISIC SCORE with the combined spur- and core-positive regularization terms")
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--samples_per_class", type=int, default=250)
    parser.add_argument("--spur_positive", type=int, default=20)
    parser.add_argument("--core_positive", type=int, default=60)
    parser.add_argument("--save_path", type=str, default="models/SCORE/")
    parser.add_argument("--seed", type=int, default=5555)
    parser.add_argument("--spur_pos_samples_orig", type=str, required=True)
    parser.add_argument("--spur_pos_samples_masks", type=str, required=True)
    parser.add_argument("--core_pos_samples_orig", type=str, required=True)
    parser.add_argument("--core_pos_samples_masks", type=str, required=True)
    parser.add_argument("--spur_pos_batch_size", type=int, default=50)
    parser.add_argument("--core_pos_batch_size", type=int, default=50)
    parser.add_argument("--fine_tuning_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--penalty_epochs", type=int, default=20)
    parser.add_argument("--encourage_epochs", type=int, default=10)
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

class FolderImageDataset(Dataset):
    
    def __init__(self, folder_path, transform=None, filenames=None):
        self.folder_path = folder_path
        self.transform = transform
        if filenames is None:
            filenames = read_images_from(folder_path)
        self.image_filenames = list(filenames)

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        name = self.image_filenames[idx]
        img = Image.open(
            os.path.join(self.folder_path, name)
        ).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, name



def read_images_from(folder_path: str):
    return [
        f for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f)) and f != ".DS_Store"
    ]   

def get_selected_loaders(
    pos_samples_orig: str,
    pos_samples_masks: str,
    pos_batch_size: int,
    positive: int,
    test_transform
):

    names = sorted(read_images_from(pos_samples_orig))[: positive]

    if len(names) < positive:
        raise ValueError(
            f"Requested {positive} positive examples, but found only {len(names)}."
        )

    orig_loader = DataLoader(
        FolderImageDataset(pos_samples_orig, test_transform, names),
        batch_size=pos_batch_size,
        shuffle=False
    )

    mask_loader = DataLoader(
        FolderImageDataset(pos_samples_masks, test_transform, names),
        batch_size=pos_batch_size,
        shuffle=False
    ) 

    return orig_loader, mask_loader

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

def avg_mask_relevance(
    model,
    attribution,
    grad_composite,
    layer_names,
    orig_loader,
    mask_loader,
    device
):
    """Mean ReLU(rel*act) at block_3 over spurious-positive mask images."""
    # Why take block_3?
    # Why use Inspection Layers?
    rel_sum = None
    n = 0
    selected_loss = torch.tensor(0.0, device=device)
    for (origs, _), (masks, _) in zip(orig_loader, mask_loader):
        origs = origs.to(device).requires_grad_()
        masks = masks.to(device).requires_grad_()

        _ = model(origs)
        attribution(
            origs,
            [{"y": 0}],
            grad_composite,
            record_layer=layer_names,
            init_rel=lambda act: act.clamp(min=0)
        )
        forward = forward_features_(model, origs)

        _ = model(masks)
        attr1 = attribution(
            masks,
            [{"y": 0}],
            grad_composite,
            record_layer=layer_names,
            init_rel=lambda act: act.clamp(min=0),
        )
        lower = torch.relu(
            attr1.relevances["block_3"] * attr1.activations["block_3"]
        )
        # Why keep last-batch coupling?
        # Keep last-batch coupling used by original script for selected_lost
        selected_loss_l1 = (forward * lower).abs().sum()
        selected_loss_l2 = (forward * lower).pow(2).sum()

        batch_sum = lower.sum(dim=0)
        rel_sum = batch_sum.clone() if rel_sum is None else rel_sum + batch_sum
        n += lower.size(0)

    return rel_sum / n, selected_loss_l1, selected_loss_l2
        

def main(
    model_name: str,
    ckpt_path: str,
    data_path: str,
    save_path: str,
    seed: int,
    spur_pos_samples_orig: str,
    spur_pos_samples_masks: str,
    spur_pos_batch_size: int,
    core_pos_samples_orig: str,
    core_pos_samples_masks: str,
    core_pos_batch_size: int,
    alpha: float,
    beta: float,
    fine_tuning_batch_size: int,
    epochs: int,
    penalty_epochs: int,
    encourage_epochs: int,
    lr: float,
    best_wga: float,
    samples_per_class: int,
    num_workers: int,
    spur_positive: int,
    core_positive: int,
):
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    orig_loader_spur, mask_loader_spur = get_selected_loaders(
        pos_samples_orig=spur_pos_samples_orig,
        pos_samples_masks=spur_pos_samples_masks,
        pos_batch_size=spur_pos_batch_size,
        positive=spur_positive,
        test_transform=test_transform
    )

    orig_loader_core, mask_loader_core = get_selected_loaders(
        pos_samples_orig=core_pos_samples_orig,
        pos_samples_masks=core_pos_samples_masks,
        pos_batch_size=core_pos_batch_size,
        positive=core_positive,
        test_transform=test_transform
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
        "batch_size": fine_tuning_batch_size,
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
            f"{alpha}_alpha_{beta}_beta_{samples_per_class}_{spur_positive}_{core_positive}_l1_and_l2_WGA.pt"
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
 

    for epoch in range(epochs):
        model.train()
        freeze_bn(model)

        run_loss = 0.0
        run_ce = 0.0
        run_spur_regularizer = 0.0
        run_core_l1 = 0.0
        run_core_l2 = 0.0
        run_core_regularizer = 0.0


        for x, y, *_ in train_loader:
            x = x.to(device).requires_grad_()
            y = y.to(device)

            spur_regularizer = torch.tensor(0.0, device=device)
            core_l1 = torch.tensor(0.0, device=device)
            core_l2 = torch.tensor(0.0, device=device)
            core_regularizer = torch.tensor(0.0, device=device)


            if epoch < penalty_epochs:
                avg_rel_spur, selected_loss_spur, _ = avg_mask_relevance(
                    model,
                    attribution,
                    grad_composite,
                    layer_names,
                    orig_loader_spur,
                    mask_loader_spur,
                    device
                )
        
                outputs = model(x)
                loss = criterion(outputs, y)
        
                # Only ordinary training images belonging to class 0 
                # receive the additional SCORE penalty.
                mask = y == 0
                x0 = x[mask].clone().detach().requires_grad_()
                # Why is this attribution not stored?
                if x0.size(0) > 0:
                    attribution(
                        x0,
                        [{"y": 0}],
                        grad_composite,
                        record_layer=layer_names,
                        init_rel = lambda act: act.clamp(min=0)
                    )
                forward_x = forward_features_(model, x0)
                selected_loss_x_spur = (forward_x * avg_rel_spur).abs().sum()

                spur_l1 = (
                    selected_loss_spur
                    + selected_loss_x_spur
                )

                spur_regularizer = alpha * spur_l1
        
                total = loss + spur_regularizer
                del avg_rel_spur
            elif epoch < penalty_epochs + encourage_epochs:
                avg_rel_core, selected_loss_core_l1, selected_loss_core_l2 = avg_mask_relevance(
                    model,
                    attribution,
                    grad_composite,
                    layer_names,
                    orig_loader_core,
                    mask_loader_core,
                    device
                )

                outputs = model(x)
                loss = criterion(outputs, y)
        
                # Only ordinary training images belonging to class 0 
                # receive the additional SCORE penalty.
                mask = y == 0
                x0 = x[mask].clone().detach().requires_grad_()
                # Why is this attribution not stored?
                if x0.size(0) > 0:
                    attribution(
                        x0,
                        [{"y": 0}],
                        grad_composite,
                        record_layer=layer_names,
                        init_rel = lambda act: act.clamp(min=0)
                    )
                forward_x = forward_features_(model, x0)
                selected_loss_x_core_l1 = (forward_x * avg_rel_core).abs().sum()
                selected_loss_x_core_l2 = (forward_x * avg_rel_core).pow(2).sum()

                core_l1 = (
                    selected_loss_core_l1
                    + selected_loss_x_core_l1
                )

                core_l2 = (
                    selected_loss_core_l2
                    + selected_loss_x_core_l2
                )

                core_regularizer = -beta * core_l1 + beta * core_l2

                total = loss + core_regularizer
                del avg_rel_core
            else:
                outputs = model(x)
                loss = criterion(outputs, y)
                total = loss
                selected_loss = torch.tensor(0.0, device=device)
        
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        
            run_loss += total.item()
            run_ce += loss.item()
            run_spur_regularizer += spur_regularizer.item()
            run_core_l1 += core_l1.item()
            run_core_l2 += core_l2.item()
            run_core_regularizer = core_regularizer.item()
            torch.cuda.empty_cache()

        drift = max_bn_drift(model, bn_snapshot)
        assert drift == 0.0, f"BN running stats moved by {drift}; freeze_bn failed"

        n_batches = len(train_loader)

        print("===============================")
        print(f"Epoch: {epoch + 1}, Loss: {run_loss / n_batches}, CE Loss: {run_ce / n_batches}")
        if epoch < penalty_epochs + encourage_epochs:
            print(
                "==PENALTY EPOCH=="
                if epoch < penalty_epochs
                else
                "==ENCOURAGE EPOCH=="
            )
        print(f"Spur Regularizer: {run_spur_regularizer / n_batches}")
        print(f"Core Regularizer: {run_core_regularizer / n_batches}")
        print(f"Core L1: {run_core_l1 / n_batches}")
        print(f"Core L2: {run_core_l2 / n_batches}")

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

    main(
        model_name,
        ckpt_path,
        data_path,
        args.save_path,
        args.seed,
        args.spur_pos_samples_orig,
        args.spur_pos_samples_masks,
        args.spur_pos_batch_size,
        args.core_pos_samples_orig,
        args.core_pos_samples_masks,
        args.core_pos_batch_size,
        args.alpha,
        args.beta,
        args.fine_tuning_batch_size,
        args.epochs,
        args.penalty_epochs,
        args.encourage_epochs,
        args.lr,
        args.best_wga,
        args.samples_per_class,
        args.num_workers,
        args.spur_positive,
        args.core_positive,
    )