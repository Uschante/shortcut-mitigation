"""
Example run:

python train_baseline.py \
  --data-dir ./data/isic/multi_groups \
  --save-dir ./baseline_models \
  --balance none \
  --lr 0.001
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import timm
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

from shortcut_mitigation.dataset.isic import ISICDataset, get_transform


def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet50 baseline on ISIC")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default=".models/baseline_models/")
    parser.add_argument("--arch", type=str, default="resnet50.a1_in1k")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--balance",
        type=str,
        choices=["none", "downsample", "upsample", "weighted"],
        default="none",
    )
    parser.add_argument("--seed", type=int, default=23578)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_loader(dataset, train, batch_size, num_workers, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_balanced_train_loader(dataset, balance, batch_size, num_workers):
    if balance == "none":
        return get_loader(dataset, True, batch_size, num_workers)

    targets = np.asarray(dataset.y_array)
    classes, counts = np.unique(targets, return_counts=True)

    if balance in {"downsample", "upsample"}:
        selected_indices = []
        target_count = counts.min() if balance == "downsample" else counts.max()

        for class_id in classes:
            class_indices = np.where(targets == class_id)[0]
            chosen = np.random.choice(
                class_indices,
                size=target_count,
                replace=balance == "upsample",
            )
            selected_indices.extend(chosen.tolist())

        balanced_dataset = Subset(dataset, selected_indices)
        return get_loader(balanced_dataset, True, batch_size, num_workers)

    if balance == "weighted":
        class_counts = np.array([np.sum(targets == class_id) for class_id in classes])
        class_weights = 1.0 / class_counts

        sample_weights = np.array([class_weights[np.where(classes == y)[0][0]] for y in targets])
        sample_weights = torch.as_tensor(sample_weights, dtype=torch.float)

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        return get_loader(dataset, True, batch_size, num_workers, sampler=sampler)

    raise ValueError(f"Unknown balance mode: {balance}")


def build_model(arch, num_classes):
    return timm.create_model(
        arch,
        pretrained=True,
        num_classes=num_classes,
    )


def update_group_accuracy(acc_groups, y, g, logits):
    preds = logits.argmax(dim=1)
    correct = preds.eq(y)

    for group_id in torch.unique(g).cpu().tolist():
        mask = g == group_id
        acc_groups[int(group_id)]["correct"] += correct[mask].sum().item()
        acc_groups[int(group_id)]["total"] += mask.sum().item()


def evaluate(model, loader, device, get_yp_func):
    model.eval()

    n_groups = loader.dataset.n_groups
    acc_groups = {
        group_id: {"correct": 0, "total": 0}
        for group_id in range(n_groups)
    }

    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for x, y, g, p, idx in loader:
            x = x.to(device)
            y = y.to(device)
            g = g.to(device)

            logits = model(x)
            preds = logits.argmax(dim=1)

            total_correct += preds.eq(y).sum().item()
            total_count += y.size(0)

            update_group_accuracy(acc_groups, y, g, logits)

    group_accuracies = {}
    for group_id, values in acc_groups.items():
        total = values["total"]
        y_label, p_label = get_yp_func(group_id)
        group_accuracies[f"accuracy_{y_label}_{p_label}"] = (
            values["correct"] / total if total > 0 else 0.0
        )

    mean_accuracy = total_correct / total_count
    worst_accuracy = min(group_accuracies.values())

    return {
        "mean_accuracy": mean_accuracy,
        "worst_accuracy": worst_accuracy,
        **group_accuracies,
    }

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    progress = tqdm(loader, desc="train", leave=False)
    for batch_idx, (x, y, g, p, idx) in enumerate(progress, start=1):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress.set_postfix(loss=running_loss / batch_idx)

    return running_loss / len(loader)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    train_transform = get_transform(
        target_resolution=(224, 224),
        train=True,
        augment_data=True,
    )
    eval_transform = get_transform(
        target_resolution=(224, 224),
        train=False,
        augment_data=False,
    )

    trainset = ISICDataset(args.data_dir, split="train", transform=train_transform)
    valset = ISICDataset(args.data_dir, split="val", transform=eval_transform)
    testset = ISICDataset(args.data_dir, split="test", transform=eval_transform)

    train_loader = get_balanced_train_loader(
        trainset,
        balance=args.balance,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_loader = get_loader(
        valset,
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = get_loader(
        testset,
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(args.arch, num_classes=trainset.n_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / (
        f"isic_{args.arch.replace('.', '_')}"
        f"_lr{args.lr}_balance-{args.balance}.pt"
    )

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = evaluate(model, val_loader, device)
        val_acc = val_metrics["mean_accuracy"]

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} "
            f"loss={train_loss:.4f} "
            f"val_acc={val_acc:.4f} "
            f"val_worst_acc={val_metrics['worst_accuracy']:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Saved best checkpoint to {save_path}")

    model.load_state_dict(torch.load(save_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)

    print("Training complete")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Test accuracy: {test_metrics['mean_accuracy']:.4f}")
    print(f"Test worst-group accuracy: {test_metrics['worst_accuracy']:.4f}")


if __name__ == "__main__":
    main()
