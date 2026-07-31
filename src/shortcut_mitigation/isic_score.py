"""ISIC free-rerun SCORE training: CE + LRP block3 penalty on positive masks."""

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
    parser = argparse.ArgumentParser(description="ISIC SCORE")
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--samples_per_class", type=int, default=250)
    parser.add_argument("--positive", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5555)
    parser.add_argument("--spur_pos_samples_orig", type=str, required=True)
    parser.add_argument("--spur_pos_samples_masks", type=str, required=True)
    parser.add_argument("--spur_pos_batch_size", type=int, default=50)
    parser.add_argument("--fine_tuning_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--penalty_epochs", type=int, default=20)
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

def read_images_from(folder_path: str):
    return [
        f for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f)) and f != ".DS_Store"
    ]    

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
    """Mean ReLU(rel*act) at block_3 over positive mask images."""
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
        # Keep last-batch coupling used by original script for selected_lost
        selected_loss = (forward * lower).abs().sum()

        batch_sum = lower.sum(dim=0)
        rel_sum = batch_sum.clone() if rel_sum is None else rel_sum + batch_sum
        n += lower.size(0)

    return rel_sum / n, selected_loss
        

def main(
    model_name: str,
    ckpt_path: str,
    data_path: str,
    seed: int,
    spur_pos_samples_orig: str,
    spur_pos_samples_masks: str,
    spur_pos_batch_size: int,
    alpha: float,
    fine_tuning_batch_size: int,
    epochs: int,
    penalty_epochs: int,
    lr: float,
    best_wga: float,
    samples_per_class: int,
    num_workers: int,
    positive: int,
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

    names = sorted(read_images_from(spur_pos_samples_orig))[: positive]

    if len(names) < positive:
        raise ValueError(
            f"Requested {positive} positive examples, but found only {len(names)}."
        )

    orig_loader = DataLoader(
        FolderImageDataset(spur_pos_samples_orig, test_transform, names),
        batch_size=spur_pos_batch_size,
        shuffle=False
    )

    mask_loader = DataLoader(
        FolderImageDataset(spur_pos_samples_masks, test_transform, names),
        batch_size=spur_pos_batch_size,
        shuffle=False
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

    print("Baseline:", evaluate(model, test_loader, device, get_yp))
    bn_snapshot = bn_running_stats(model)

    best_wga = best_wga


    save_path = (
            f"./models/SCORE/"
            f"{alpha}_{samples_per_class}_{positive}_WGA.pt"
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
 

    for epoch in range(epochs):
        model.train()
        freeze_bn(model)
        run_loss = run_ce = run_lrp = 0.0

        for x, y, *_ in train_loader:
            x = x.to(device).requires_grad_()
            y = y.to(device)

            if epoch < penalty_epochs:
                avg_rel, selected_loss = avg_mask_relevance(
                    model,
                    attribution,
                    grad_composite,
                    layer_names,
                    orig_loader,
                    mask_loader,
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
                selected_loss_x = (forward_x * avg_rel).abs().sum()
        
                total = loss + alpha * (selected_loss + selected_loss_x)
                del avg_rel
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
            run_lrp += selected_loss.item()
            torch.cuda.empty_cache()

        drift = max_bn_drift(model, bn_snapshot)
        assert drift == 0.0, f"BN running stats moved by {drift}; freeze_bn failed"

        n_batches = len(train_loader)
        print(
            f"Epoch {epoch + 1}, Loss: {run_loss / n_batches}, "
            f"CE Loss: {run_ce / n_batches}, LRP Loss: {run_lrp / n_batches}"
        )
        metrics = evaluate(model, test_loader, device, get_yp)
        print(metrics)
        if metrics["worst_accuracy"] > best_wga:
            best_wga = metrics["worst_accuracy"]
            torch.save(model.state_dict(), save_path)
            
    print(f"Best worst_group accuracy: {best_wga}")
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
        args.seed,
        args.spur_pos_samples_orig,
        args.spur_pos_samples_masks,
        args.spur_pos_batch_size,
        args.alpha,
        args.fine_tuning_batch_size,
        args.epochs,
        args.penalty_epochs,
        args.lr,
        args.best_wga,
        args.samples_per_class,
        args.num_workers,
        args.positive,
    )