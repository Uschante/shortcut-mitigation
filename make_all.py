"""Reproducibility entry point for the repeated-seed RQ2 evaluation.

This script currently runs only the four RQ2 configurations derived from
Experiments 09 and 10:

* original SCORE;
* Selective SCORE with tau in {0.20, 0.33, 0.50}.

Each configuration is run with every seed in ``SEEDS``. Experiment 11 is
intentionally not part of ``RUN_CONFIGURATIONS`` yet.

Completed configurations are resumed from a validated ``result.json`` and
checkpoint when their full run specification still matches. Pass ``--force``
to ignore completed results and rerun all twelve configurations.

Data protocol
-------------
``ISICDataset`` reads ``metadata_train_test_split.csv``. Its ``split`` column
uses 0=train, 1=validation, and 2=test. Experiments 09 and 10 instantiated all
three predefined splits, but concatenated validation into training and used
test WGA for epoch-by-epoch checkpoint selection. This entry point corrects
that protocol: validation is never included in training, and test is evaluated
exactly once per run after the validation-selected checkpoint has been loaded.

Evaluation protocol
-------------------
checkpoint selection = highest validation WGA
final reporting = test WGA and AVG at that checkpoint
repeated-seed result = mean +/- sample std over three training seeds

Scientific settings are shared by all methods. Defaults reproduce Experiments
09/10: ResNet-50 checkpoint initialization, Adam, lr=1e-3, batch size 64, 45
epochs, 20 regularized epochs, alpha=1, 250 training examples per class,
training augmentation, positive-sample construction, and block_3 attribution.
The only method-level difference is which channels the SCORE penalty selects.

Normalization notes
-------------------
Experiment 09 and Experiment 10 otherwise share their scientific defaults, but
their initial checkpoint thresholds differed (Experiment 09 used 0.65 in Python
and 0.55 in its launcher; Experiment 10 used 0.0). A pre-existing threshold can
prevent any checkpoint from being saved, so this script starts at negative
infinity and always selects the observed maximum validation WGA. Experiment 09
also cleared the CUDA cache after each batch while Experiment 10 did not; that
non-scientific memory-management difference is omitted from the shared loop.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
from functools import partial
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from zennit.core import Composite

from crp.attribution import CondAttribution
from shortcut_mitigation.dataset.isic import (
    ISICDataset,
    SPLIT_MAPPINGS,
    get_isic,
    get_loader,
    get_transform,
)
from shortcut_mitigation.helper import ISICDatasetAdapter, load_config
from shortcut_mitigation.timm_resnet import forward_features_, get_resnet50
from shortcut_mitigation.train_baseline import evaluate


# The original experiments used 5555. The other two fixed seeds extend it to a
# repeated-seed evaluation. These seeds control training randomness only.
SEEDS = [5555, 5556, 5557]

# Training membership is selected once with the original seed, then reused for
# every method and training seed. It is deliberately separate from SEEDS.
DATASET_SELECTION_SEED = 5555

RUN_CONFIGURATIONS: Sequence[Tuple[str, Optional[float]]] = (
    ("score", None),
    ("selective", 0.20),
    ("selective", 0.33),
    ("selective", 0.50),
)

RECORD_LAYER = "block_3"
RELEVANCE_THRESHOLD = 1e-12
RESULT_SCHEMA_VERSION = 1

RESULT_FIELDS = [
    "method",
    "tau",
    "training_seed",
    "best_validation_wga",
    "selected_epoch",
    "validation_avg_at_selected_epoch",
    "test_wga",
    "test_avg",
    "epoch_1_neuron_count",
    "epoch_1_regularizer_magnitude",
    "checkpoint_path",
    "training_membership_sha256",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the repeated-seed RQ2 SCORE/Selective SCORE evaluation"
    )
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--data_path_org", default="data/processed/org_images")
    parser.add_argument("--data_path_masks_spur", default="data/processed/spur_pos_masks")
    parser.add_argument("--data_path_masks_core", default="data/processed/core_pos_masks")
    parser.add_argument("--output_dir", default="outputs/make_all")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--samples_per_class", type=int, default=250)
    parser.add_argument("--batch_size_fine_tuning", type=int, default=64)
    parser.add_argument("--epochs_total", type=int, default=45)
    parser.add_argument("--epochs_regularization", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun all configurations even when valid completed results exist",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set every random generator used by model training and data loading."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_data_loader_worker(_worker_id: int) -> None:
    """Seed NumPy/Python from the deterministic PyTorch worker seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def balance_dataset(dataset: Dataset, n_per_class: int, seed: int) -> List[int]:
    """Return a fixed class-balanced subset, without changing split membership."""
    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[int]] = {}
    for index, label in enumerate(dataset.y_array):
        by_class.setdefault(int(label), []).append(index)

    indices: List[int] = []
    # Preserve Experiment 09/10's class insertion order so seed 5555 selects
    # the same examples as before, while decoupling selection from run seeds.
    for label, class_indices in by_class.items():
        if len(class_indices) < n_per_class:
            raise ValueError(
                f"Class {label} has {len(class_indices)} training samples, "
                f"but {n_per_class} were requested"
            )
        indices.extend(
            rng.choice(class_indices, size=n_per_class, replace=False).tolist()
        )
    return indices


def membership_digest(sample_ids: Sequence[str]) -> str:
    """Create an order-independent fingerprint for auditing dataset membership."""
    payload = "\n".join(sorted(str(sample_id) for sample_id in sample_ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_predefined_splits(
    trainset: ISICDataset,
    valset: ISICDataset,
    testset: ISICDataset,
) -> Dict[str, object]:
    """Fail fast if the CSV-defined train/validation/test partitions overlap."""
    datasets = {"train": trainset, "val": valset, "test": testset}
    id_sets = {
        split_name: set(map(str, dataset.filename_array))
        for split_name, dataset in datasets.items()
    }

    for split_name, dataset in datasets.items():
        expected_id = SPLIT_MAPPINGS[split_name]
        actual_ids = set(map(int, dataset.split_array.tolist()))
        if actual_ids != {expected_id}:
            raise ValueError(
                f"Predefined {split_name} dataset contains split values "
                f"{sorted(actual_ids)}, expected only {expected_id}"
            )

    overlaps = {
        "train_validation": sorted(id_sets["train"] & id_sets["val"]),
        "train_test": sorted(id_sets["train"] & id_sets["test"]),
        "validation_test": sorted(id_sets["val"] & id_sets["test"]),
    }
    nonempty_overlaps = {name: ids for name, ids in overlaps.items() if ids}
    if nonempty_overlaps:
        overlap_counts = {name: len(ids) for name, ids in nonempty_overlaps.items()}
        raise ValueError(f"Sample IDs overlap across predefined splits: {overlap_counts}")

    # ISICDataset/evaluate encode groups using n_places. Matching label/place
    # vocabularies ensure that validation and test WGA use the same group IDs.
    train_labels = set(map(int, trainset.y_array.tolist()))
    train_places = set(map(int, trainset.p_array.tolist()))
    if train_labels != {0, 1} or train_places != {0, 1} or trainset.n_groups != 4:
        raise ValueError(
            "Expected binary ISIC labels and patch indicators forming four groups; "
            f"got labels={sorted(train_labels)}, places={sorted(train_places)}, "
            f"n_groups={trainset.n_groups}"
        )

    evaluation_group_counts: Dict[str, Dict[str, int]] = {}
    for split_name, dataset in (("validation", valset), ("test", testset)):
        labels = set(map(int, dataset.y_array.tolist()))
        places = set(map(int, dataset.p_array.tolist()))
        if labels != train_labels or places != train_places:
            raise ValueError(
                f"{split_name} label/place values ({sorted(labels)}, {sorted(places)}) "
                f"do not match training ({sorted(train_labels)}, {sorted(train_places)}); "
                "WGA group encoding would be inconsistent"
            )
        present_groups = set(map(int, dataset.group_array.tolist()))
        if dataset.n_groups != 4 or present_groups != {0, 1, 2, 3}:
            raise ValueError(
                f"Predefined {split_name} split must contain all four ISIC groups; "
                f"got n_groups={dataset.n_groups}, present={sorted(present_groups)}"
            )
        evaluation_group_counts[split_name] = {
            f"y_{group_id // 2}_patch_{group_id % 2}": int(
                (dataset.group_array == group_id).sum()
            )
            for group_id in range(4)
        }

    return {
        "metadata_filename": "metadata_train_test_split.csv",
        "split_column": "split",
        "split_values": {"train": 0, "validation": 1, "test": 2},
        "split_counts": {name: len(dataset) for name, dataset in datasets.items()},
        "overlap_counts": {name: len(ids) for name, ids in overlaps.items()},
        "evaluation_group_counts": evaluation_group_counts,
        "split_membership_sha256": {
            name: membership_digest(list(ids)) for name, ids in id_sets.items()
        },
    }


def prepare_datasets(
    data_path: str,
    samples_per_class: int,
) -> Tuple[Subset, ISICDataset, ISICDataset, Dict[str, object]]:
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

    trainset = ISICDataset(data_path, split="train", transform=train_transform)
    valset = ISICDataset(data_path, split="val", transform=eval_transform)
    testset = ISICDataset(data_path, split="test", transform=eval_transform)

    split_audit = verify_predefined_splits(trainset, valset, testset)
    train_indices = balance_dataset(
        trainset,
        samples_per_class,
        seed=DATASET_SELECTION_SEED,
    )
    train_subset = Subset(trainset, train_indices)
    selected_ids = [str(trainset.filename_array[index]) for index in train_indices]

    split_audit.update(
        {
            "training_subset_count": len(train_indices),
            "samples_per_class": samples_per_class,
            "dataset_selection_seed": DATASET_SELECTION_SEED,
            "training_subset_membership_sha256": membership_digest(selected_ids),
            "training_subset_sample_ids_in_selection_order": selected_ids,
            "note": (
                "Experiments 09/10 appended validation to training. make_all.py uses "
                "only this fixed subset of the predefined training split."
            ),
        }
    )
    return train_subset, valset, testset, split_audit


def get_batch_positive_samples(
    data_path_orig: str,
    data_path_masks: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load all paired original/masked positive samples as in Experiments 09/10."""
    originals = get_isic(data_path=data_path_orig, split="train", preprocessing=True)
    masks = get_isic(data_path=data_path_masks, split="train", preprocessing=True)

    if len(originals) != len(masks):
        raise ValueError(
            f"Positive original/mask lengths differ: {len(originals)} != {len(masks)}"
        )
    if len(originals) == 0:
        raise ValueError("The positive-sample dataset is empty")

    originals_loader = DataLoader(
        ISICDatasetAdapter(originals),
        batch_size=len(originals),
        shuffle=False,
    )
    masks_loader = DataLoader(
        ISICDatasetAdapter(masks),
        batch_size=len(masks),
        shuffle=False,
    )
    if len(originals_loader) != 1 or len(masks_loader) != 1:
        raise AssertionError("Expected each positive-sample loader to yield one batch")

    batch_originals, _ = next(iter(originals_loader))
    batch_masks, _ = next(iter(masks_loader))
    return batch_originals, batch_masks


def get_y_p(group: int, n_places: int) -> Tuple[int, int]:
    return group // n_places, group % n_places


def bn_running_stats(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: module.running_mean.detach().clone()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.running_mean is not None
    }


def max_bn_drift(
    model: torch.nn.Module,
    snapshot: Dict[str, torch.Tensor],
) -> float:
    differences = [
        (module.running_mean - snapshot[name]).abs().max().item()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.running_mean is not None
    ]
    return max(differences) if differences else 0.0


def freeze_bn(model: torch.nn.Module) -> torch.nn.Module:
    """Keep BN statistics fixed during CE and positive-mask forward passes."""
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    return model


def calculate_rel_masks(
    model: torch.nn.Module,
    attribution: CondAttribution,
    grad_composite: Composite,
    batch_pos_masks: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute ReLU(relevance * activation) at block_3, as in Experiments 09/10."""
    masks = batch_pos_masks.to(device).requires_grad_()
    _ = model(masks)
    attr = attribution(
        masks,
        [{"y": 0}],
        grad_composite,
        record_layer=[RECORD_LAYER],
        init_rel=lambda activation: activation.clamp(min=0),
    )
    return torch.relu(
        attr.relevances[RECORD_LAYER] * attr.activations[RECORD_LAYER]
    )


def preference_scores(
    rel_masks_spur: torch.Tensor,
    rel_masks_core: torch.Tensor,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    avg_rel_spur = rel_masks_spur.mean(dim=(0, 2, 3))
    avg_rel_core = rel_masks_core.mean(dim=(0, 2, 3))
    avg_rel_spur_norm = avg_rel_spur / (avg_rel_spur.sum() + epsilon)
    avg_rel_core_norm = avg_rel_core / (avg_rel_core.sum() + epsilon)
    scores = (avg_rel_spur_norm - avg_rel_core_norm) / (
        avg_rel_spur_norm + avg_rel_core_norm + epsilon
    )
    return scores, avg_rel_spur, avg_rel_core


def calculate_selected_loss(
    model: torch.nn.Module,
    samples: torch.Tensor,
    rel_masks: torch.Tensor,
    selected_neurons: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    samples = samples.to(device)
    features = forward_features_(model, samples)
    return (
        features[:, selected_neurons, :, :]
        * rel_masks[:, selected_neurons, :, :]
    ).abs().sum()


def calculate_regularization_value(
    model: torch.nn.Module,
    device: torch.device,
    labels: torch.Tensor,
    images: torch.Tensor,
    batch_pos_masks_spur: torch.Tensor,
    batch_pos_masks_core: torch.Tensor,
    batch_pos_origs_spur: torch.Tensor,
    attribution: CondAttribution,
    grad_composite: Composite,
    method: str,
    tau: Optional[float],
) -> Tuple[torch.Tensor, int]:
    rel_masks_spur = calculate_rel_masks(
        model,
        attribution,
        grad_composite,
        batch_pos_masks_spur,
        device,
    )
    rel_masks_core = calculate_rel_masks(
        model,
        attribution,
        grad_composite,
        batch_pos_masks_core,
        device,
    )
    scores, avg_rel_spur, avg_rel_core = preference_scores(
        rel_masks_spur,
        rel_masks_core,
    )

    if method == "score":
        # Original SCORE penalizes all channels. For its reported neuron count,
        # Experiment 09's corresponding analysis defines contributing neurons as
        # all channels not classified as irrelevant by its relevance threshold.
        selected_neurons = torch.arange(rel_masks_spur.shape[1], device=device)
        relevant = (avg_rel_spur > RELEVANCE_THRESHOLD) | (
            avg_rel_core > RELEVANCE_THRESHOLD
        )
        reported_neuron_count = int(relevant.sum().item())
    elif method == "selective":
        if tau is None:
            raise ValueError("Selective SCORE requires tau")
        selected_neurons = torch.where(scores > tau)[0]
        reported_neuron_count = len(selected_neurons)
    else:
        raise ValueError(f"Unknown method: {method}")

    selected_loss_positive = calculate_selected_loss(
        model,
        batch_pos_origs_spur,
        rel_masks_spur,
        selected_neurons,
        device,
    )

    avg_rel_mask_spur = rel_masks_spur.mean(dim=0, keepdim=True)
    class_zero_mask = labels == 0
    if class_zero_mask.any():
        class_zero_images = images[class_zero_mask].detach().clone().requires_grad_()
        selected_loss_training = calculate_selected_loss(
            model,
            class_zero_images,
            avg_rel_mask_spur,
            selected_neurons,
            device,
        )
    else:
        selected_loss_training = torch.tensor(0.0, device=device)

    return selected_loss_positive + selected_loss_training, reported_neuron_count


def method_directory_name(method: str, tau: Optional[float]) -> str:
    if method == "score":
        return "score"
    if tau is None:
        raise ValueError("Selective SCORE requires tau")
    return f"selective_tau_{int(round(tau * 100)):03d}"


def build_run_spec(
    *,
    args: argparse.Namespace,
    seed: int,
    method: str,
    tau: Optional[float],
    model_name: str,
    ckpt_path: str,
    data_path: str,
    split_audit: Dict[str, object],
) -> Dict[str, object]:
    """Describe every input that must match before a result may be resumed."""
    initial_checkpoint = Path(ckpt_path).resolve()
    checkpoint_stat = initial_checkpoint.stat()
    return {
        "protocol_version": RESULT_SCHEMA_VERSION,
        "training_seed": seed,
        "method": method,
        "tau": tau,
        "model_name": model_name,
        "initial_checkpoint": str(initial_checkpoint),
        "initial_checkpoint_size": checkpoint_stat.st_size,
        "initial_checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "data_path": str(Path(data_path).resolve()),
        "data_path_org": str(Path(args.data_path_org).resolve()),
        "data_path_masks_spur": str(Path(args.data_path_masks_spur).resolve()),
        "data_path_masks_core": str(Path(args.data_path_masks_core).resolve()),
        "split_membership_sha256": split_audit["split_membership_sha256"],
        "training_membership_sha256": split_audit[
            "training_subset_membership_sha256"
        ],
        "dataset_selection_seed": DATASET_SELECTION_SEED,
        "samples_per_class": args.samples_per_class,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "batch_size": args.batch_size_fine_tuning,
        "epochs_total": args.epochs_total,
        "epochs_regularization": args.epochs_regularization,
        "alpha": args.alpha,
        "num_workers": args.num_workers,
        "worker_seeding": "torch.initial_seed modulo 2**32 -> NumPy and Python",
        "record_layer": RECORD_LAYER,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "training_augmentation": True,
        "batch_norm_running_statistics_frozen": True,
        "checkpoint_selection": "highest validation WGA; earliest epoch on ties",
        "test_evaluations_per_completed_run": 1,
    }


def load_completed_result(
    *,
    result_path: Path,
    expected_checkpoint_path: Path,
    expected_run_spec: Dict[str, object],
) -> Tuple[Optional[Dict[str, object]], str]:
    """Return a completed result only when its schema, inputs, and checkpoint match."""
    if not result_path.is_file():
        return None, "result.json does not exist"

    try:
        with result_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"result.json cannot be read: {error}"

    if not isinstance(result, dict):
        return None, "result.json root is not an object"
    if result.get("result_schema_version") != RESULT_SCHEMA_VERSION:
        return None, "result schema version is missing or outdated"
    if result.get("run_spec") != expected_run_spec:
        return None, "saved run specification does not match this invocation"

    missing_fields = [field for field in RESULT_FIELDS if field not in result]
    if missing_fields:
        return None, f"result.json is missing fields: {missing_fields}"

    expected_method = expected_run_spec["method"]
    expected_tau = expected_run_spec["tau"]
    expected_seed = expected_run_spec["training_seed"]
    expected_membership = expected_run_spec["training_membership_sha256"]
    if (
        result["method"] != expected_method
        or result["tau"] != expected_tau
        or result["training_seed"] != expected_seed
        or result["training_membership_sha256"] != expected_membership
    ):
        return None, "result identity fields do not match the requested run"

    selected_epoch = result["selected_epoch"]
    if type(selected_epoch) is not int or not (
        1 <= selected_epoch <= int(expected_run_spec["epochs_total"])
    ):
        return None, "selected_epoch is invalid"

    bounded_metric_fields = (
        "best_validation_wga",
        "validation_avg_at_selected_epoch",
        "test_wga",
        "test_avg",
    )
    for field in bounded_metric_fields:
        value = result[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{field} is not numeric"
        if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            return None, f"{field} is outside [0, 1] or non-finite"

    nonnegative_fields = (
        "epoch_1_neuron_count",
        "epoch_1_regularizer_magnitude",
    )
    for field in nonnegative_fields:
        value = result[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{field} is not numeric"
        if not math.isfinite(float(value)) or float(value) < 0.0:
            return None, f"{field} is negative or non-finite"

    try:
        saved_checkpoint_path = Path(str(result["checkpoint_path"])).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        return None, f"checkpoint path is invalid: {error}"
    expected_checkpoint_path = expected_checkpoint_path.resolve()
    if saved_checkpoint_path != expected_checkpoint_path:
        return None, "checkpoint path does not match the requested run"
    if not expected_checkpoint_path.is_file():
        return None, "validation-selected checkpoint is missing"
    try:
        checkpoint_stat = expected_checkpoint_path.stat()
    except OSError as error:
        return None, f"validation-selected checkpoint cannot be inspected: {error}"
    if checkpoint_stat.st_size == 0:
        return None, "validation-selected checkpoint is empty"
    expected_checkpoint_identity = {
        "size": checkpoint_stat.st_size,
        "mtime_ns": checkpoint_stat.st_mtime_ns,
    }
    if result.get("checkpoint_identity") != expected_checkpoint_identity:
        return None, "checkpoint identity does not match the completed result"

    return result, "valid completed result"


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_experiment(
    *,
    seed: int,
    method: str,
    tau: Optional[float],
    model_name: str,
    ckpt_path: str,
    train_subset: Subset,
    valset: ISICDataset,
    testset: ISICDataset,
    batch_pos_origs_spur: torch.Tensor,
    batch_pos_masks_spur: torch.Tensor,
    batch_pos_masks_core: torch.Tensor,
    output_dir: Path,
    alpha: float,
    batch_size: int,
    epochs_total: int,
    epochs_regularization: int,
    lr: float,
    num_workers: int,
    training_membership_sha256: str,
    run_spec: Dict[str, object],
) -> Dict[str, object]:
    """Train one configuration, select by validation WGA, then test once."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = output_dir / f"seed_{seed}" / method_directory_name(method, tau)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_validation_wga.pt"

    # A dedicated generator makes shuffle order and worker/augmentation seeds
    # match across methods for a given training seed.
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    loader_kwargs = {
        "sampler": None,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    train_loader = get_loader(
        train_subset,
        train=True,
        generator=train_generator,
        worker_init_fn=seed_data_loader_worker,
        **loader_kwargs,
    )
    val_loader = get_loader(valset, train=False, **loader_kwargs)
    test_loader = get_loader(testset, train=False, **loader_kwargs)

    get_yp = partial(get_y_p, n_places=valset.n_places)

    model = get_resnet50(
        model_name=model_name,
        ckpt_path=ckpt_path,
        num_classes=2,
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    attribution = CondAttribution(model, no_param_grad=False)
    grad_composite = Composite()
    bn_snapshot = bn_running_stats(model)

    best_validation_wga = float("-inf")
    validation_avg_at_selected_epoch = float("nan")
    selected_epoch = -1
    epoch_1_neuron_count: Optional[float] = None
    epoch_1_regularizer_magnitude: Optional[float] = None
    validation_history: List[Dict[str, object]] = []

    print("=" * 72)
    print(f"seed={seed} method={method} tau={tau}")
    print(f"checkpoint selection uses validation WGA; test is deferred until the end")

    for epoch in range(epochs_total):
        model.train()
        freeze_bn(model)

        running_loss = 0.0
        running_ce = 0.0
        running_regularizer = 0.0
        running_neuron_count = 0

        for images, labels, *_ in train_loader:
            images = images.to(device).requires_grad_()
            labels = labels.to(device)

            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            regularizer = torch.tensor(0.0, device=device)

            if epoch < epochs_regularization:
                regularizer, neuron_count = calculate_regularization_value(
                    model=model,
                    device=device,
                    labels=labels,
                    images=images,
                    batch_pos_masks_spur=batch_pos_masks_spur,
                    batch_pos_masks_core=batch_pos_masks_core,
                    batch_pos_origs_spur=batch_pos_origs_spur,
                    attribution=attribution,
                    grad_composite=grad_composite,
                    method=method,
                    tau=tau,
                )
                total_loss = ce_loss + alpha * regularizer
                running_neuron_count += neuron_count
            else:
                total_loss = ce_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_ce += ce_loss.item()
            running_regularizer += regularizer.item()

        drift = max_bn_drift(model, bn_snapshot)
        if drift != 0.0:
            raise AssertionError(f"BN running stats moved by {drift}; freeze_bn failed")

        n_batches = len(train_loader)
        avg_regularizer = running_regularizer / n_batches
        avg_neuron_count = (
            running_neuron_count / n_batches if epoch < epochs_regularization else None
        )
        if epoch == 0:
            epoch_1_regularizer_magnitude = avg_regularizer
            epoch_1_neuron_count = avg_neuron_count

        # Validation, not test, is the sole source of checkpoint-selection WGA.
        validation_metrics = evaluate(model, val_loader, device, get_yp)
        validation_wga = validation_metrics["worst_accuracy"]
        validation_avg = validation_metrics["mean_accuracy"]
        validation_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": running_loss / n_batches,
                "train_ce": running_ce / n_batches,
                "regularizer_magnitude": avg_regularizer,
                "neuron_count": avg_neuron_count,
                "validation_wga": validation_wga,
                "validation_avg": validation_avg,
            }
        )

        print(
            f"epoch={epoch + 1:03d}/{epochs_total} "
            f"loss={running_loss / n_batches:.6g} "
            f"ce={running_ce / n_batches:.6g} "
            f"regularizer={avg_regularizer:.6g} "
            f"validation_wga={validation_wga:.6f} "
            f"validation_avg={validation_avg:.6f}"
        )

        # Strict improvement preserves the earliest checkpoint when WGA ties.
        if validation_wga > best_validation_wga:
            best_validation_wga = validation_wga
            validation_avg_at_selected_epoch = validation_avg
            selected_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint_path)

    history_fields = [
        "epoch",
        "train_loss",
        "train_ce",
        "regularizer_magnitude",
        "neuron_count",
        "validation_wga",
        "validation_avg",
    ]
    write_csv(run_dir / "validation_history.csv", validation_history, history_fields)

    if selected_epoch < 1 or not checkpoint_path.exists():
        raise RuntimeError("No validation-selected checkpoint was saved")

    # This is the only test-set evaluation in the run.
    selected_state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(selected_state, strict=True)
    test_metrics = evaluate(model, test_loader, device, get_yp)
    checkpoint_stat = checkpoint_path.stat()

    result: Dict[str, object] = {
        "method": method,
        "tau": tau,
        "training_seed": seed,
        "best_validation_wga": best_validation_wga,
        "selected_epoch": selected_epoch,
        "validation_avg_at_selected_epoch": validation_avg_at_selected_epoch,
        "test_wga": test_metrics["worst_accuracy"],
        "test_avg": test_metrics["mean_accuracy"],
        "epoch_1_neuron_count": epoch_1_neuron_count,
        "epoch_1_regularizer_magnitude": epoch_1_regularizer_magnitude,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_identity": {
            "size": checkpoint_stat.st_size,
            "mtime_ns": checkpoint_stat.st_mtime_ns,
        },
        "training_membership_sha256": training_membership_sha256,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "run_spec": run_spec,
    }
    write_json(run_dir / "result.json", result)

    print(
        f"selected_epoch={selected_epoch} "
        f"best_validation_wga={best_validation_wga:.6f} "
        f"test_wga={test_metrics['worst_accuracy']:.6f} "
        f"test_avg={test_metrics['mean_accuracy']:.6f}"
    )

    del model, optimizer, attribution, grad_composite
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def aggregate_results(results: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, Optional[float]], List[Dict[str, object]]] = {}
    for result in results:
        key = (str(result["method"]), result["tau"])
        grouped.setdefault(key, []).append(result)

    summary: List[Dict[str, object]] = []
    for (method, tau), rows in grouped.items():
        if len(rows) != len(SEEDS):
            raise ValueError(
                f"Expected {len(SEEDS)} runs for {method}, tau={tau}; got {len(rows)}"
            )

        test_wgas = [float(row["test_wga"]) for row in rows]
        test_avgs = [float(row["test_avg"]) for row in rows]
        neuron_counts = [float(row["epoch_1_neuron_count"]) for row in rows]
        regularizers = [
            float(row["epoch_1_regularizer_magnitude"]) for row in rows
        ]
        summary.append(
            {
                "method": method,
                "tau": tau,
                "n_seeds": len(rows),
                "test_wga_mean": mean(test_wgas),
                "test_wga_sample_std": stdev(test_wgas),
                "test_avg_mean": mean(test_avgs),
                "test_avg_sample_std": stdev(test_avgs),
                "epoch_1_neuron_count_mean": mean(neuron_counts),
                "epoch_1_neuron_count_sample_std": stdev(neuron_counts),
                "epoch_1_regularizer_magnitude_mean": mean(regularizers),
                "epoch_1_regularizer_magnitude_sample_std": stdev(regularizers),
            }
        )
    return summary


def main() -> None:
    args = parse_args()
    if args.epochs_total < 1:
        raise ValueError("epochs_total must be at least 1")
    if args.epochs_regularization < 1:
        raise ValueError(
            "epochs_regularization must be at least 1 to report Epoch-1 RQ2 quantities"
        )

    config = load_config(args.config_file)
    model_name = config["model_name"]
    data_path = config["data_path"]
    initial_ckpt_path = config["ckpt_path"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_subset, valset, testset, split_audit = prepare_datasets(
        data_path=data_path,
        samples_per_class=args.samples_per_class,
    )
    write_json(output_dir / "split_audit.json", split_audit)
    training_membership_sha256 = str(
        split_audit["training_subset_membership_sha256"]
    )

    run_manifest = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "seeds": SEEDS,
        "dataset_selection_seed": DATASET_SELECTION_SEED,
        "run_configurations": [
            {"method": method, "tau": tau}
            for method, tau in RUN_CONFIGURATIONS
        ],
        "checkpoint_selection": "highest validation WGA (earliest epoch on ties)",
        "final_reporting": "one test evaluation after loading selected checkpoint",
        "sample_standard_deviation_ddof": 1,
        "experiment_11_included": False,
        "force_rerun": args.force,
        "resume_policy": (
            "Reuse result.json only when its schema, complete run specification, "
            "metrics, identity fields, and checkpoint path are valid."
        ),
        "normalized_inconsistencies": [
            (
                "Experiments 09/10 appended validation to training; make_all.py "
                "trains only on the predefined training split."
            ),
            (
                "Experiment 09 and 10 used different initial best-WGA floors; "
                "make_all.py starts at negative infinity and selects the maximum "
                "observed validation WGA."
            ),
            (
                "Experiment 09 cleared the CUDA cache per batch while Experiment "
                "10 did not; the shared loop omits this non-scientific difference."
            ),
        ],
        "scientific_settings": {
            "model_name": model_name,
            "initial_checkpoint": initial_ckpt_path,
            "optimizer": "Adam",
            "learning_rate": args.lr,
            "batch_size": args.batch_size_fine_tuning,
            "epochs_total": args.epochs_total,
            "epochs_regularization": args.epochs_regularization,
            "alpha": args.alpha,
            "samples_per_class": args.samples_per_class,
            "record_layer": RECORD_LAYER,
            "training_augmentation": True,
            "batch_norm_running_statistics_frozen": True,
        },
    }
    write_json(output_dir / "run_manifest.json", run_manifest)

    results: List[Dict[str, object]] = []
    positive_batches: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None
    for seed in SEEDS:
        for method, tau in RUN_CONFIGURATIONS:
            run_dir = output_dir / f"seed_{seed}" / method_directory_name(method, tau)
            run_checkpoint_path = run_dir / "best_validation_wga.pt"
            result_path = run_dir / "result.json"
            run_spec = build_run_spec(
                args=args,
                seed=seed,
                method=method,
                tau=tau,
                model_name=model_name,
                ckpt_path=initial_ckpt_path,
                data_path=data_path,
                split_audit=split_audit,
            )

            if not args.force:
                completed_result, resume_reason = load_completed_result(
                    result_path=result_path,
                    expected_checkpoint_path=run_checkpoint_path,
                    expected_run_spec=run_spec,
                )
                if completed_result is not None:
                    print(
                        f"Reusing completed run: seed={seed} method={method} "
                        f"tau={tau} ({result_path})"
                    )
                    results.append(completed_result)
                    write_csv(
                        output_dir / "results_per_run.csv",
                        results,
                        RESULT_FIELDS,
                    )
                    continue
                if result_path.exists():
                    print(
                        f"Not reusing seed={seed} method={method} tau={tau}: "
                        f"{resume_reason}. The configuration will be rerun."
                    )
            else:
                print(f"--force: rerunning seed={seed} method={method} tau={tau}")

            if positive_batches is None:
                # Keep the exact positive-sample construction used by
                # Experiments 09/10, but load image tensors only when at least
                # one configuration actually needs training.
                batch_pos_origs_spur, batch_pos_masks_spur = (
                    get_batch_positive_samples(
                        args.data_path_org,
                        args.data_path_masks_spur,
                    )
                )
                # Core-positive originals were loaded but unused by both old
                # objectives. Preserve their pairing/shape check, then discard.
                batch_pos_origs_core, batch_pos_masks_core = (
                    get_batch_positive_samples(
                        args.data_path_org,
                        args.data_path_masks_core,
                    )
                )
                if batch_pos_origs_spur.shape != batch_pos_origs_core.shape:
                    raise ValueError(
                        "Spurious/core positive original batches have different shapes"
                    )
                positive_batches = (
                    batch_pos_origs_spur,
                    batch_pos_masks_spur,
                    batch_pos_masks_core,
                )
                del batch_pos_origs_core

            (
                batch_pos_origs_spur,
                batch_pos_masks_spur,
                batch_pos_masks_core,
            ) = positive_batches
            result = run_experiment(
                seed=seed,
                method=method,
                tau=tau,
                model_name=model_name,
                ckpt_path=initial_ckpt_path,
                train_subset=train_subset,
                valset=valset,
                testset=testset,
                batch_pos_origs_spur=batch_pos_origs_spur,
                batch_pos_masks_spur=batch_pos_masks_spur,
                batch_pos_masks_core=batch_pos_masks_core,
                output_dir=output_dir,
                alpha=args.alpha,
                batch_size=args.batch_size_fine_tuning,
                epochs_total=args.epochs_total,
                epochs_regularization=args.epochs_regularization,
                lr=args.lr,
                num_workers=args.num_workers,
                training_membership_sha256=training_membership_sha256,
                run_spec=run_spec,
            )
            results.append(result)
            # Persist completed runs immediately in case a long cluster job stops.
            write_csv(output_dir / "results_per_run.csv", results, RESULT_FIELDS)

    summary = aggregate_results(results)
    summary_fields = [
        "method",
        "tau",
        "n_seeds",
        "test_wga_mean",
        "test_wga_sample_std",
        "test_avg_mean",
        "test_avg_sample_std",
        "epoch_1_neuron_count_mean",
        "epoch_1_neuron_count_sample_std",
        "epoch_1_regularizer_magnitude_mean",
        "epoch_1_regularizer_magnitude_sample_std",
    ]
    write_csv(output_dir / "results_summary.csv", summary, summary_fields)
    print(f"Wrote per-run results to {output_dir / 'results_per_run.csv'}")
    print(f"Wrote repeated-seed summary to {output_dir / 'results_summary.csv'}")


if __name__ == "__main__":
    main()
