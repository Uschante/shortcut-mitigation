"""Reproducibility entry point for the repeated-seed RQ2 evaluation.

This script runs five canonical RQ2 configurations derived from Experiments
09, 10, and 11:

* original SCORE;
* Selective SCORE with tau in {0.20, 0.33, 0.50};
* the Naive Combined Objective.

Each configuration is run with every seed in ``SEEDS``.

Completed configurations are resumed from a validated ``result.json`` and
checkpoint when their full run specification still matches. Pass ``--force``
to ignore completed results and rerun all 25 configurations.

Data protocol
-------------
``ISICDataset`` reads ``metadata_train_test_split.csv``. Its ``split`` column
uses 0=train, 1=validation, and 2=test. Experiments 09 and 10 instantiated all
three predefined splits, but concatenated validation into training and used
test WGA for epoch-by-epoch checkpoint selection. For this controlled old-SCORE
reproduction, the optimization dataset concatenates 250 randomly sampled
examples per class from the predefined training split with the full predefined
validation split. Test WGA and AVG are evaluated after every epoch, and highest
test WGA selects the checkpoint.

Evaluation protocol
-------------------
epoch evaluation = validation WGA/AVG and test WGA/AVG after every epoch
checkpoint selection = highest test WGA (earliest epoch on ties)
final reporting = test WGA and AVG from the selected epoch
repeated-seed result = mean +/- sample std over five training seeds

Scientific settings are shared by all methods. The fine-tuning dataset has 740
samples: 250 sampled benign and 250 sampled malignant training examples plus
all 240 validation examples. Spurious-positive examples are not forced into the
sampled subset. Defaults use the paper-aligned alpha=0.05 while retaining the
provided implementation's
ResNet-50 checkpoint, Adam, lr=1e-3, batch size 64, 45 epochs, 20 regularized
epochs, training augmentation, positive-mask construction, and block_3
attribution. SCORE and Selective SCORE differ only in which channels the
spurious penalty selects. The Naive Combined Objective applies all-channel
spurious and core terms as reconstructed from Experiment 11, with
``CE + 0.05 * R_S - 0.05 * R_C`` during the first 20 epochs.
Original SCORE and Combined additionally emit per-epoch raw regularizer,
regularized-epoch neuron-type contribution, and (for Combined) 90%-mass overlap
audits. These audits are detached from the same regularizer computations used
for training.

Normalization notes
-------------------
Experiment 09 and Experiment 10 otherwise share their scientific defaults, but
their initial checkpoint thresholds differed (Experiment 09 used 0.65 in Python
and 0.55 in its launcher; Experiment 10 used 0.0). A pre-existing threshold can
prevent any checkpoint from being saved, so this script starts at negative
infinity and always selects the observed maximum test WGA. Experiment 09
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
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


# The original experiments used 5555. The other four fixed seeds extend it to a
# repeated-seed evaluation. These seeds control training randomness only.
SEEDS = [5555, 5556, 5557, 5558, 5559]

# Training membership is selected once with the original seed, then reused for
# every method and training seed. It is deliberately separate from SEEDS.
DATASET_SELECTION_SEED = 5555
D_FT_TOTAL_SIZE = 1000
D_FT_SAMPLES_PER_CLASS = 500
EXPECTED_SPURIOUS_POSITIVE_SAMPLES = 65
OLD_SCORE_SAMPLES_PER_CLASS = 250
OLD_SCORE_SAMPLED_TRAIN_SIZE = 500
OLD_SCORE_VALIDATION_SIZE = 240
OLD_SCORE_OPTIMIZATION_SIZE = 740
COMBINED_BETA = 1.0
EXPECTED_BLOCK_3_CHANNELS = 2048

RUN_CONFIGURATIONS: Sequence[Tuple[str, Optional[float]]] = (
    ("score", None),
    ("selective", 0.20),
    ("selective", 0.33),
    ("selective", 0.50),
    ("combined", None),
)

RECORD_LAYER = "block_3"
RELEVANCE_THRESHOLD = 1e-12
SPECIALIZATION_PREFERENCE_THRESHOLD = 0.33
PREFERENCE_EPSILON = 1e-6
DOMINANT_MASS_FRACTION = 0.90
ANALYSIS_RELATIVE_TOLERANCE = 1e-5
ANALYSIS_ABSOLUTE_TOLERANCE = 1e-5
NEURON_TYPES = (
    "spurious_specialized",
    "mixed",
    "core_specialized",
    "irrelevant",
)
RESULT_SCHEMA_VERSION = 7

RESULT_FIELDS = [
    "method",
    "tau",
    "training_seed",
    "alpha",
    "beta",
    "d_ft_total_size",
    "d_ft_benign_count",
    "d_ft_malignant_count",
    "d_ft_spurious_positive_count",
    "d_ft_additional_benign_count",
    "d_ft_sampled_malignant_count",
    "dataset_selection_seed",
    "d_ft_membership_sha256",
    "best_test_wga",
    "selected_epoch",
    "test_avg_at_selected_epoch",
    "validation_wga_at_selected_epoch",
    "validation_avg_at_selected_epoch",
    "epoch_1_neuron_count",
    "epoch_1_regularizer_magnitude",
    "checkpoint_path",
    "training_membership_sha256",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the repeated-seed RQ2 SCORE, Selective SCORE, and Naive "
            "Combined Objective evaluation"
        )
    )
    parser.add_argument("--config_file", default="configs/resnet50.yaml")
    parser.add_argument("--data_path_org", default="data/processed/org_images")
    parser.add_argument("--data_path_masks_spur", default="data/processed/spur_pos_masks")
    parser.add_argument("--data_path_masks_core", default="data/processed/core_pos_masks")
    parser.add_argument("--output_dir", default="outputs/make_all")
    parser.add_argument("--alpha", type=float, default=1.0)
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


def canonical_isic_sample_id(filename: str) -> str:
    """Match one ISIC sample across original/mask representations by identity."""
    stem = Path(str(filename)).stem
    for representation_suffix in ("_spur", "_core"):
        if stem.endswith(representation_suffix):
            stem = stem[: -len(representation_suffix)]
    if stem.startswith("ISIC_"):
        stem = stem[len("ISIC_") :]
    elif stem.startswith("_"):
        stem = stem[1:]
    if not stem:
        raise ValueError(f"Cannot derive an ISIC sample ID from {filename!r}")
    return stem


def get_spurious_positive_sample_ids(data_path_org: str) -> List[str]:
    """Read and validate the 65 positive-original identities without loading images."""
    positives = get_isic(data_path=data_path_org, split="train", preprocessing=True)
    filenames = list(map(str, positives.filename_array.tolist()))
    canonical_ids = [canonical_isic_sample_id(filename) for filename in filenames]

    if len(canonical_ids) != EXPECTED_SPURIOUS_POSITIVE_SAMPLES:
        raise ValueError(
            "Expected exactly "
            f"{EXPECTED_SPURIOUS_POSITIVE_SAMPLES} spurious-positive originals, "
            f"found {len(canonical_ids)} in {data_path_org}"
        )
    if len(set(canonical_ids)) != len(canonical_ids):
        duplicates = sorted(
            sample_id
            for sample_id in set(canonical_ids)
            if canonical_ids.count(sample_id) > 1
        )
        raise ValueError(f"Duplicate spurious-positive sample IDs: {duplicates}")
    if set(map(int, positives.y_array.tolist())) != {0}:
        raise ValueError("Every spurious-positive original must have benign label 0")
    if set(map(int, positives.p_array.tolist())) != {1}:
        raise ValueError("Every spurious-positive original must have patch label 1")
    if set(map(int, positives.split_array.tolist())) != {SPLIT_MAPPINGS["train"]}:
        raise ValueError("Every spurious-positive original must be marked as train")
    return canonical_ids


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
    samples_per_class: Optional[int] = None,
    spurious_positive_sample_ids: Optional[Sequence[str]] = None,
) -> Tuple[Dataset, ISICDataset, ISICDataset, Dict[str, object]]:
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
    if spurious_positive_sample_ids is None:
        if samples_per_class is None:
            raise ValueError("samples_per_class is required for old SCORE sampling")
        train_indices = balance_dataset(
            trainset,
            samples_per_class,
            seed=DATASET_SELECTION_SEED,
        )
        sampled_train_subset = Subset(trainset, train_indices)
        optimization_dataset = ConcatDataset([sampled_train_subset, valset])
        selected_ids = [str(trainset.filename_array[index]) for index in train_indices]
        validation_ids = list(map(str, valset.filename_array))
        optimization_ids = selected_ids + validation_ids
        sampled_labels = [int(trainset.y_array[index]) for index in train_indices]
        sampled_groups = [int(trainset.group_array[index]) for index in train_indices]
        validation_labels = list(map(int, valset.y_array.tolist()))
        validation_groups = list(map(int, valset.group_array.tolist()))
        sampled_class_counts = {
            label: sampled_labels.count(label) for label in range(2)
        }
        sampled_group_counts = {
            group: sampled_groups.count(group) for group in range(4)
        }
        validation_class_counts = {
            label: validation_labels.count(label) for label in range(2)
        }
        validation_group_counts = {
            group: validation_groups.count(group) for group in range(4)
        }

        if samples_per_class != OLD_SCORE_SAMPLES_PER_CLASS:
            raise AssertionError(
                "Old SCORE reproduction requires exactly "
                f"{OLD_SCORE_SAMPLES_PER_CLASS} samples per class"
            )
        if len(sampled_train_subset) != OLD_SCORE_SAMPLED_TRAIN_SIZE:
            raise AssertionError(
                f"Sampled training subset has {len(sampled_train_subset)} samples, "
                f"expected {OLD_SCORE_SAMPLED_TRAIN_SIZE}"
            )
        if sampled_class_counts != {0: 250, 1: 250}:
            raise AssertionError(
                f"Sampled training class counts are {sampled_class_counts}, "
                "expected {0: 250, 1: 250}"
            )
        if len(valset) != OLD_SCORE_VALIDATION_SIZE:
            raise AssertionError(
                f"Validation subset has {len(valset)} samples, "
                f"expected {OLD_SCORE_VALIDATION_SIZE}"
            )
        if len(optimization_dataset) != OLD_SCORE_OPTIMIZATION_SIZE:
            raise AssertionError(
                f"Optimization dataset has {len(optimization_dataset)} samples, "
                f"expected {OLD_SCORE_OPTIMIZATION_SIZE}"
            )

        print(
            "Sampled predefined-training subset: "
            f"size={len(sampled_train_subset)} "
            f"class_counts={sampled_class_counts} "
            f"group_counts={sampled_group_counts}"
        )
        print(
            "Appended predefined-validation subset: "
            f"size={len(valset)} "
            f"class_counts={validation_class_counts} "
            f"group_counts={validation_group_counts}"
        )
        print(f"Optimization dataset size: {len(optimization_dataset)}")

        optimization_labels = sampled_labels + validation_labels
        split_audit.update(
            {
                "training_subset_count": len(optimization_dataset),
                "samples_per_class": samples_per_class,
                "dataset_selection_seed": DATASET_SELECTION_SEED,
                "training_subset_membership_sha256": membership_digest(
                    optimization_ids
                ),
                "training_subset_sample_ids_in_selection_order": optimization_ids,
                "dataset_protocol": (
                    "old SCORE: 250 sampled training samples per class plus full "
                    "predefined validation split"
                ),
                "d_ft": {
                    "total_size": len(optimization_dataset),
                    "benign_count": optimization_labels.count(0),
                    "malignant_count": optimization_labels.count(1),
                    "intentionally_included_spurious_positive_count": 0,
                    "additional_benign_count": sampled_class_counts[0],
                    "sampled_malignant_count": sampled_class_counts[1],
                    "spurious_positive_canonical_ids": [],
                    "positive_patch_metadata_mismatches": [],
                    "sample_ids_in_selection_order": optimization_ids,
                    "canonical_sample_ids_in_selection_order": [
                        canonical_isic_sample_id(sample_id)
                        for sample_id in optimization_ids
                    ],
                    "membership_sha256": membership_digest(optimization_ids),
                    "validation_overlap_count": len(valset),
                    "test_overlap_count": 0,
                    "sampled_training_component": {
                        "total_size": len(sampled_train_subset),
                        "class_counts": sampled_class_counts,
                        "group_counts": sampled_group_counts,
                        "transform": "training augmentation",
                    },
                    "validation_component": {
                        "total_size": len(valset),
                        "class_counts": validation_class_counts,
                        "group_counts": validation_group_counts,
                        "transform": "deterministic validation transform",
                    },
                },
                "note": (
                    "The full predefined validation dataset is both appended to the "
                    "optimization dataset and retained for validation evaluation, "
                    "matching the old SCORE protocol."
                ),
            }
        )
        return optimization_dataset, valset, testset, split_audit

    positive_canonical_ids = list(map(str, spurious_positive_sample_ids))
    if len(positive_canonical_ids) != EXPECTED_SPURIOUS_POSITIVE_SAMPLES:
        raise ValueError(
            f"D_ft requires {EXPECTED_SPURIOUS_POSITIVE_SAMPLES} positive IDs; "
            f"received {len(positive_canonical_ids)}"
        )
    if len(set(positive_canonical_ids)) != len(positive_canonical_ids):
        raise ValueError("Spurious-positive IDs for D_ft are not unique")

    train_index_by_canonical_id: Dict[str, int] = {}
    for index, filename in enumerate(trainset.filename_array):
        canonical_id = canonical_isic_sample_id(str(filename))
        if canonical_id in train_index_by_canonical_id:
            raise ValueError(
                f"Canonical sample ID {canonical_id!r} occurs more than once in "
                "the predefined training split"
            )
        train_index_by_canonical_id[canonical_id] = index

    missing_positive_ids = sorted(
        set(positive_canonical_ids) - set(train_index_by_canonical_id)
    )
    if missing_positive_ids:
        raise ValueError(
            "Spurious-positive samples are missing from the predefined training "
            f"split and D_ft cannot be constructed faithfully: {missing_positive_ids}"
        )

    positive_indices = [
        train_index_by_canonical_id[sample_id]
        for sample_id in positive_canonical_ids
    ]
    invalid_positive_rows = [
        str(trainset.filename_array[index])
        for index in positive_indices
        if int(trainset.y_array[index]) != 0
    ]
    if invalid_positive_rows:
        raise ValueError(
            "Matched positive samples are not benign predefined-training rows: "
            f"{invalid_positive_rows}"
        )
    positive_patch_metadata_mismatches = [
        {
            "canonical_sample_id": positive_canonical_ids[position],
            "main_isic_filename": str(trainset.filename_array[index]),
            "processed_positive_patches": 1,
            "main_isic_patches": int(trainset.p_array[index]),
        }
        for position, index in enumerate(positive_indices)
        if int(trainset.p_array[index]) != 1
    ]

    positive_index_set = set(positive_indices)
    benign_candidates = [
        index
        for index, label in enumerate(trainset.y_array)
        if int(label) == 0 and index not in positive_index_set
    ]
    malignant_candidates = [
        index
        for index, label in enumerate(trainset.y_array)
        if int(label) == 1
    ]
    additional_benign_count = D_FT_SAMPLES_PER_CLASS - len(positive_indices)
    if len(benign_candidates) < additional_benign_count:
        raise ValueError(
            f"Need {additional_benign_count} additional benign samples for D_ft, "
            f"but only {len(benign_candidates)} are available"
        )
    if len(malignant_candidates) < D_FT_SAMPLES_PER_CLASS:
        raise ValueError(
            f"Need {D_FT_SAMPLES_PER_CLASS} malignant samples for D_ft, "
            f"but only {len(malignant_candidates)} are available"
        )

    rng = np.random.default_rng(DATASET_SELECTION_SEED)
    additional_benign_indices = rng.choice(
        benign_candidates,
        size=additional_benign_count,
        replace=False,
    ).tolist()
    malignant_indices = rng.choice(
        malignant_candidates,
        size=D_FT_SAMPLES_PER_CLASS,
        replace=False,
    ).tolist()
    d_ft_indices = positive_indices + additional_benign_indices + malignant_indices

    if len(d_ft_indices) != D_FT_TOTAL_SIZE:
        raise AssertionError(
            f"D_ft has {len(d_ft_indices)} samples, expected {D_FT_TOTAL_SIZE}"
        )
    if len(set(d_ft_indices)) != len(d_ft_indices):
        raise AssertionError("D_ft contains duplicate dataset indices")

    d_ft_labels = [int(trainset.y_array[index]) for index in d_ft_indices]
    benign_count = d_ft_labels.count(0)
    malignant_count = d_ft_labels.count(1)
    if benign_count != D_FT_SAMPLES_PER_CLASS:
        raise AssertionError(
            f"D_ft has {benign_count} benign samples, expected {D_FT_SAMPLES_PER_CLASS}"
        )
    if malignant_count != D_FT_SAMPLES_PER_CLASS:
        raise AssertionError(
            f"D_ft has {malignant_count} malignant samples, "
            f"expected {D_FT_SAMPLES_PER_CLASS}"
        )

    d_ft_ids = [str(trainset.filename_array[index]) for index in d_ft_indices]
    d_ft_canonical_ids = [canonical_isic_sample_id(sample_id) for sample_id in d_ft_ids]
    positive_canonical_set = set(positive_canonical_ids)
    included_positive_ids = [
        sample_id
        for sample_id in d_ft_canonical_ids
        if sample_id in positive_canonical_set
    ]
    if (
        len(included_positive_ids) != EXPECTED_SPURIOUS_POSITIVE_SAMPLES
        or set(included_positive_ids) != positive_canonical_set
    ):
        raise AssertionError(
            "Not every intended spurious-positive sample is included exactly once "
            f"in D_ft: included {sorted(included_positive_ids)}"
        )

    val_canonical_ids = {
        canonical_isic_sample_id(str(sample_id)) for sample_id in valset.filename_array
    }
    test_canonical_ids = {
        canonical_isic_sample_id(str(sample_id)) for sample_id in testset.filename_array
    }
    d_ft_canonical_set = set(d_ft_canonical_ids)
    if d_ft_canonical_set & val_canonical_ids:
        raise AssertionError("D_ft overlaps the predefined validation split")
    if d_ft_canonical_set & test_canonical_ids:
        raise AssertionError("D_ft overlaps the predefined test split")

    train_subset = Subset(trainset, d_ft_indices)
    split_audit.update(
        {
            "dataset_protocol": "SCORE-style D_ft with retained positive samples",
            "dataset_selection_seed": DATASET_SELECTION_SEED,
            "training_subset_count": len(d_ft_indices),
            "training_subset_membership_sha256": membership_digest(d_ft_ids),
            "training_subset_sample_ids_in_selection_order": d_ft_ids,
            "d_ft": {
                "total_size": len(d_ft_indices),
                "benign_count": benign_count,
                "malignant_count": malignant_count,
                "intentionally_included_spurious_positive_count": len(
                    positive_indices
                ),
                "additional_benign_count": len(additional_benign_indices),
                "sampled_malignant_count": len(malignant_indices),
                "spurious_positive_canonical_ids": positive_canonical_ids,
                "positive_patch_metadata_mismatches": (
                    positive_patch_metadata_mismatches
                ),
                "sample_ids_in_selection_order": d_ft_ids,
                "canonical_sample_ids_in_selection_order": d_ft_canonical_ids,
                "membership_sha256": membership_digest(d_ft_ids),
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
            },
            "note": (
                "D_ft uses only the predefined training split. Validation and test "
                "remain exclusively evaluation splits."
            ),
        }
    )
    return train_subset, valset, testset, split_audit


def dataset_sample_ids(dataset: Dataset) -> List[str]:
    """Return sample IDs in iteration order without loading transformed images."""
    if isinstance(dataset, ConcatDataset):
        return [
            sample_id
            for component in dataset.datasets
            for sample_id in dataset_sample_ids(component)
        ]
    if isinstance(dataset, Subset):
        parent_ids = dataset_sample_ids(dataset.dataset)
        return [parent_ids[int(index)] for index in dataset.indices]
    if isinstance(dataset, ISICDataset):
        return list(map(str, dataset.filename_array))
    raise TypeError(f"Cannot audit sample IDs for dataset type {type(dataset).__name__}")


def assert_d_ft_membership(
    train_subset: Dataset,
    expected_membership_sha256: str,
) -> None:
    """Ensure every method receives the exact audited optimization membership."""
    if len(train_subset) != OLD_SCORE_OPTIMIZATION_SIZE:
        raise AssertionError(
            f"Optimization dataset size changed before a run: {len(train_subset)}"
        )
    sample_ids = dataset_sample_ids(train_subset)
    actual_digest = membership_digest(sample_ids)
    if actual_digest != expected_membership_sha256:
        raise AssertionError(
            "Optimization membership differs from the audit shared by all runs"
        )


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

    original_ids = [
        canonical_isic_sample_id(str(filename))
        for filename in originals.filename_array
    ]
    mask_ids = [
        canonical_isic_sample_id(str(filename)) for filename in masks.filename_array
    ]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError("Positive-original sample IDs are not unique")
    if len(set(mask_ids)) != len(mask_ids):
        raise ValueError("Positive-mask sample IDs are not unique")
    if original_ids != mask_ids:
        missing_masks = sorted(set(original_ids) - set(mask_ids))
        unexpected_masks = sorted(set(mask_ids) - set(original_ids))
        raise ValueError(
            "Positive originals and masks are not aligned by sample identity and "
            f"order; missing masks={missing_masks}, unexpected masks={unexpected_masks}"
        )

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
    epsilon: float = PREFERENCE_EPSILON,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    avg_rel_spur = rel_masks_spur.mean(dim=(0, 2, 3))
    avg_rel_core = rel_masks_core.mean(dim=(0, 2, 3))
    avg_rel_spur_norm = avg_rel_spur / (avg_rel_spur.sum() + epsilon)
    avg_rel_core_norm = avg_rel_core / (avg_rel_core.sum() + epsilon)
    scores = (avg_rel_spur_norm - avg_rel_core_norm) / (
        avg_rel_spur_norm + avg_rel_core_norm + epsilon
    )
    return scores, avg_rel_spur, avg_rel_core


def classify_neuron_types(
    rel_masks_spur: torch.Tensor,
    rel_masks_core: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Return the shared Experiment-11 specialization assignment for one batch."""
    scores, avg_rel_spur, avg_rel_core = preference_scores(
        rel_masks_spur.detach(),
        rel_masks_core.detach(),
    )
    relevant = (avg_rel_spur > RELEVANCE_THRESHOLD) | (
        avg_rel_core > RELEVANCE_THRESHOLD
    )
    spurious = relevant & (scores > SPECIALIZATION_PREFERENCE_THRESHOLD)
    core = relevant & (scores < -SPECIALIZATION_PREFERENCE_THRESHOLD)
    mixed = relevant & ~(spurious | core)
    neuron_type_masks = {
        "spurious_specialized": spurious,
        "mixed": mixed,
        "core_specialized": core,
        "irrelevant": ~relevant,
    }
    memberships_per_channel = torch.stack(
        tuple(neuron_type_masks.values()),
        dim=0,
    ).to(torch.int8).sum(dim=0)
    if memberships_per_channel.numel() != EXPECTED_BLOCK_3_CHANNELS:
        raise AssertionError(
            "Neuron-type masks contain "
            f"{memberships_per_channel.numel()} channels, expected "
            f"{EXPECTED_BLOCK_3_CHANNELS}"
        )
    if not bool(torch.all(memberships_per_channel == 1).item()):
        raise AssertionError(
            "Neuron-type masks must be mutually exclusive and partition all channels"
        )
    return neuron_type_masks


def assert_analysis_totals_close(
    observed: float,
    expected: float,
    context: str,
) -> None:
    """Check detached analysis reductions without entering the training graph."""
    if not math.isclose(
        observed,
        expected,
        rel_tol=ANALYSIS_RELATIVE_TOLERANCE,
        abs_tol=ANALYSIS_ABSOLUTE_TOLERANCE,
    ):
        raise AssertionError(
            f"{context}: observed {observed}, expected {expected}"
        )


def top_contributing_neurons(
    values: torch.Tensor,
    fraction: float = DOMINANT_MASS_FRACTION,
) -> Set[int]:
    """Smallest descending-contribution set reaching the requested mass."""
    total = values.sum()
    if total.item() == 0.0:
        return set()
    indices = torch.argsort(values, descending=True)
    cumulative = torch.cumsum(values[indices], dim=0) / total
    count = int(
        torch.searchsorted(
            cumulative,
            torch.tensor(fraction, dtype=cumulative.dtype),
        ).item()
    ) + 1
    return set(map(int, indices[:count].tolist()))


def assert_dominant_set_reaches_mass(
    values: torch.Tensor,
    neurons: Set[int],
    context: str,
    fraction: float = DOMINANT_MASS_FRACTION,
) -> None:
    """Verify that a nonempty detached dominant set reaches its target mass."""
    if not neurons:
        return
    total = float(values.sum().item())
    selected = float(values[sorted(neurons)].sum().item())
    required = fraction * total
    tolerance = max(
        ANALYSIS_ABSOLUTE_TOLERANCE,
        ANALYSIS_RELATIVE_TOLERANCE * max(abs(selected), abs(required)),
    )
    if selected + tolerance < required:
        raise AssertionError(
            f"{context}: selected mass {selected} does not reach "
            f"{fraction:.0%} of total {total}"
        )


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


def calculate_all_channel_regularization_value(
    model: torch.nn.Module,
    device: torch.device,
    labels: torch.Tensor,
    images: torch.Tensor,
    rel_masks: torch.Tensor,
    batch_pos_origs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reproduce one all-channel L1 term from Experiment 11."""
    if rel_masks.shape[1] != EXPECTED_BLOCK_3_CHANNELS:
        raise AssertionError(
            f"Expected {EXPECTED_BLOCK_3_CHANNELS} block_3 channels, "
            f"found {rel_masks.shape[1]}"
        )
    all_channels = torch.arange(rel_masks.shape[1], device=device)
    positive_features = forward_features_(model, batch_pos_origs.to(device))
    positive_weighted = (
        positive_features[:, all_channels, :, :]
        * rel_masks[:, all_channels, :, :]
    ).abs()
    loss_positive = positive_weighted.sum()

    avg_rel_mask = rel_masks.mean(dim=0, keepdim=True)
    class_zero_mask = labels == 0
    has_class_zero = bool(class_zero_mask.any())
    if has_class_zero:
        class_zero_images = images[class_zero_mask].detach().clone().requires_grad_()
        training_features = forward_features_(model, class_zero_images.to(device))
        training_weighted = (
            training_features[:, all_channels, :, :]
            * avg_rel_mask[:, all_channels, :, :]
        ).abs()
        loss_training = training_weighted.sum()
    else:
        loss_training = torch.tensor(0.0, device=device)

    regularizer = loss_positive + loss_training
    per_neuron_positive = positive_weighted.detach().sum(dim=(0, 2, 3))
    if has_class_zero:
        per_neuron_training = training_weighted.detach().sum(dim=(0, 2, 3))
    else:
        per_neuron_training = torch.zeros_like(per_neuron_positive)
    per_neuron = per_neuron_positive + per_neuron_training
    assert_analysis_totals_close(
        float(per_neuron.sum().item()),
        float(regularizer.detach().item()),
        "Per-neuron contributions do not sum to the raw regularizer",
    )
    return regularizer, per_neuron


def calculate_score_regularization_with_analysis(
    model: torch.nn.Module,
    device: torch.device,
    labels: torch.Tensor,
    images: torch.Tensor,
    batch_pos_masks_spur: torch.Tensor,
    batch_pos_masks_core: torch.Tensor,
    batch_pos_origs_spur: torch.Tensor,
    attribution: CondAttribution,
    grad_composite: Composite,
) -> Tuple[torch.Tensor, int, Dict[str, torch.Tensor], torch.Tensor]:
    """Compute SCORE once and expose detached values needed for analysis."""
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
    regularizer, per_neuron = calculate_all_channel_regularization_value(
        model=model,
        device=device,
        labels=labels,
        images=images,
        rel_masks=rel_masks_spur,
        batch_pos_origs=batch_pos_origs_spur,
    )
    neuron_type_masks = classify_neuron_types(rel_masks_spur, rel_masks_core)
    reported_neuron_count = EXPECTED_BLOCK_3_CHANNELS - int(
        neuron_type_masks["irrelevant"].sum().item()
    )
    return regularizer, reported_neuron_count, neuron_type_masks, per_neuron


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
    if method == "combined":
        if tau is not None:
            raise ValueError("Naive Combined Objective does not use tau")
        return "combined"
    if method != "selective":
        raise ValueError(f"Unknown method: {method}")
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
    required_analysis_files = ["epoch_metrics.csv"]
    if method in {"score", "combined"}:
        required_analysis_files.append("neuron_type_contributions.csv")
    if method == "combined":
        required_analysis_files.extend(
            ["dominant_overlap.csv", "dominant_neuron_sets.json"]
        )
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
        "d_ft_membership_sha256": split_audit["d_ft"][
            "membership_sha256"
        ],
        "dataset_selection_seed": DATASET_SELECTION_SEED,
        "d_ft_total_size": split_audit["d_ft"]["total_size"],
        "d_ft_benign_count": split_audit["d_ft"]["benign_count"],
        "d_ft_malignant_count": split_audit["d_ft"]["malignant_count"],
        "d_ft_spurious_positive_count": split_audit["d_ft"][
            "intentionally_included_spurious_positive_count"
        ],
        "d_ft_additional_benign_count": split_audit["d_ft"][
            "additional_benign_count"
        ],
        "d_ft_sampled_malignant_count": split_audit["d_ft"][
            "sampled_malignant_count"
        ],
        "d_ft_sample_ids_in_selection_order": split_audit["d_ft"][
            "sample_ids_in_selection_order"
        ],
        "d_ft_positive_patch_metadata_mismatches": split_audit["d_ft"][
            "positive_patch_metadata_mismatches"
        ],
        "dataset_protocol": split_audit["dataset_protocol"],
        "sampled_training_subset_size": split_audit["d_ft"][
            "sampled_training_component"
        ]["total_size"],
        "appended_validation_subset_size": split_audit["d_ft"][
            "validation_component"
        ]["total_size"],
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "batch_size": args.batch_size_fine_tuning,
        "epochs_total": args.epochs_total,
        "epochs_regularization": args.epochs_regularization,
        "alpha": args.alpha,
        "beta": COMBINED_BETA if method == "combined" else None,
        "training_objective": (
            "CE + alpha * R_S - beta * R_C"
            if method == "combined"
            else (
                "CE + alpha * R_S (all channels)"
                if method == "score"
                else "CE + alpha * R_S (Preference Score-selected channels)"
            )
        ),
        "combined_objective_definition": (
            {
                "spurious_positive_inputs": "spurious-positive originals",
                "spurious_relevance_inputs": "spurious-positive masks",
                "core_positive_inputs": "originals paired with core-positive masks",
                "core_relevance_inputs": "core-positive masks",
                "training_inputs_per_term": "benign samples in the CE batch",
                "channels_per_term": EXPECTED_BLOCK_3_CHANNELS,
                "reduction_per_term": "absolute value then unnormalized sum",
                "training_relevance_mask": "mean over the 65 positive masks",
                "relevance_masks_recomputed": "every regularized training batch",
            }
            if method == "combined"
            else None
        ),
        "analysis_logging_version": 2,
        "required_analysis_files": required_analysis_files,
        "neuron_specialization": (
            {
                "epsilon": PREFERENCE_EPSILON,
                "relevance_threshold": RELEVANCE_THRESHOLD,
                "preference_threshold": SPECIALIZATION_PREFERENCE_THRESHOLD,
                "single_assignment_per_batch": True,
                "assignment_shared_between_combined_terms": method == "combined",
                "percentage_aggregation": "epoch totals before division",
                "rows_written_for_regularized_epochs_only": True,
                "total_channels_per_row": EXPECTED_BLOCK_3_CHANNELS,
                "integrity_relative_tolerance": ANALYSIS_RELATIVE_TOLERANCE,
                "integrity_absolute_tolerance": ANALYSIS_ABSOLUTE_TOLERANCE,
                "dominant_mass_fraction": (
                    DOMINANT_MASS_FRACTION if method == "combined" else None
                ),
            }
            if method in {"score", "combined"}
            else None
        ),
        "num_workers": args.num_workers,
        "worker_seeding": "torch.initial_seed modulo 2**32 -> NumPy and Python",
        "record_layer": RECORD_LAYER,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "sampled_training_augmentation": True,
        "appended_validation_augmentation": False,
        "batch_norm_running_statistics_frozen": True,
        "checkpoint_selection": "highest test WGA; earliest epoch on ties",
        "test_evaluations_per_completed_run": args.epochs_total,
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
        or result["alpha"] != expected_run_spec["alpha"]
        or result["beta"] != expected_run_spec["beta"]
        or result["d_ft_total_size"] != expected_run_spec["d_ft_total_size"]
        or result["d_ft_benign_count"] != expected_run_spec["d_ft_benign_count"]
        or result["d_ft_malignant_count"]
        != expected_run_spec["d_ft_malignant_count"]
        or result["d_ft_spurious_positive_count"]
        != expected_run_spec["d_ft_spurious_positive_count"]
        or result["d_ft_additional_benign_count"]
        != expected_run_spec["d_ft_additional_benign_count"]
        or result["d_ft_sampled_malignant_count"]
        != expected_run_spec["d_ft_sampled_malignant_count"]
        or result["dataset_selection_seed"]
        != expected_run_spec["dataset_selection_seed"]
        or result["d_ft_membership_sha256"]
        != expected_run_spec["d_ft_membership_sha256"]
    ):
        return None, "result identity fields do not match the requested run"

    selected_epoch = result["selected_epoch"]
    if type(selected_epoch) is not int or not (
        1 <= selected_epoch <= int(expected_run_spec["epochs_total"])
    ):
        return None, "selected_epoch is invalid"

    bounded_metric_fields = (
        "best_test_wga",
        "test_avg_at_selected_epoch",
        "validation_wga_at_selected_epoch",
        "validation_avg_at_selected_epoch",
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
    if expected_method == "combined":
        for field in nonnegative_fields:
            if result[field] is not None:
                return None, f"{field} must be null for the Combined Objective"
    else:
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
        return None, "test-WGA-selected checkpoint is missing"
    try:
        checkpoint_stat = expected_checkpoint_path.stat()
    except OSError as error:
        return None, f"test-WGA-selected checkpoint cannot be inspected: {error}"
    if checkpoint_stat.st_size == 0:
        return None, "test-WGA-selected checkpoint is empty"
    expected_checkpoint_identity = {
        "size": checkpoint_stat.st_size,
        "mtime_ns": checkpoint_stat.st_mtime_ns,
    }
    if result.get("checkpoint_identity") != expected_checkpoint_identity:
        return None, "checkpoint identity does not match the completed result"

    for filename in expected_run_spec["required_analysis_files"]:
        analysis_path = result_path.parent / str(filename)
        if not analysis_path.is_file():
            return None, f"required analysis file is missing: {filename}"
        try:
            if analysis_path.stat().st_size == 0:
                return None, f"required analysis file is empty: {filename}"
        except OSError as error:
            return None, f"required analysis file cannot be inspected: {error}"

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


def validate_analysis_output_sizes(
    *,
    method: str,
    epochs_total: int,
    epochs_regularization: int,
    neuron_type_rows: Sequence[Dict[str, object]],
    dominant_rows: Sequence[Dict[str, object]],
    dominant_sets: Dict[str, Dict[str, List[int]]],
) -> None:
    """Validate analysis cardinalities before a run is marked complete."""
    analyzed_epochs = min(epochs_total, epochs_regularization)
    if method == "score":
        expected_neuron_type_rows = analyzed_epochs * len(NEURON_TYPES)
        if len(neuron_type_rows) != expected_neuron_type_rows:
            raise AssertionError(
                "SCORE neuron-type row count is "
                f"{len(neuron_type_rows)}, expected {expected_neuron_type_rows}"
            )
    elif method == "combined":
        expected_neuron_type_rows = analyzed_epochs * 2 * len(NEURON_TYPES)
        if len(neuron_type_rows) != expected_neuron_type_rows:
            raise AssertionError(
                "Combined neuron-type row count is "
                f"{len(neuron_type_rows)}, expected {expected_neuron_type_rows}"
            )
        if len(dominant_rows) != analyzed_epochs:
            raise AssertionError(
                "Combined dominant-overlap row count is "
                f"{len(dominant_rows)}, expected {analyzed_epochs}"
            )
        expected_epochs = {
            str(epoch) for epoch in range(1, analyzed_epochs + 1)
        }
        if set(dominant_sets) != expected_epochs:
            raise AssertionError(
                "Combined dominant-neuron JSON epochs are "
                f"{sorted(dominant_sets)}, expected {sorted(expected_epochs)}"
            )


def run_experiment(
    *,
    seed: int,
    method: str,
    tau: Optional[float],
    model_name: str,
    ckpt_path: str,
    train_subset: Dataset,
    valset: ISICDataset,
    testset: ISICDataset,
    batch_pos_origs_spur: torch.Tensor,
    batch_pos_origs_core: torch.Tensor,
    batch_pos_masks_spur: torch.Tensor,
    batch_pos_masks_core: torch.Tensor,
    output_dir: Path,
    alpha: float,
    beta: Optional[float],
    batch_size: int,
    epochs_total: int,
    epochs_regularization: int,
    lr: float,
    num_workers: int,
    training_membership_sha256: str,
    run_spec: Dict[str, object],
) -> Dict[str, object]:
    """Train one configuration and select the earliest epoch with maximum test WGA."""
    assert_d_ft_membership(train_subset, training_membership_sha256)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = output_dir / f"seed_{seed}" / method_directory_name(method, tau)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_test_wga.pt"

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

    best_test_wga = float("-inf")
    test_avg_at_selected_epoch = float("nan")
    validation_wga_at_selected_epoch = float("nan")
    validation_avg_at_selected_epoch = float("nan")
    selected_epoch = -1
    epoch_1_neuron_count: Optional[float] = None
    epoch_1_regularizer_magnitude: Optional[float] = None
    epoch_metrics_history: List[Dict[str, object]] = []
    neuron_type_contribution_rows: List[Dict[str, object]] = []
    dominant_overlap_rows: List[Dict[str, object]] = []
    dominant_neuron_sets: Dict[str, Dict[str, List[int]]] = {}

    print("=" * 72)
    print(f"seed={seed} method={method} tau={tau}")
    print(
        "checkpoint selection uses highest test WGA; test WGA/AVG are "
        "evaluated after every epoch"
    )

    for epoch in range(epochs_total):
        model.train()
        freeze_bn(model)

        running_loss = 0.0
        running_ce = 0.0
        running_regularizer = 0.0
        running_neuron_count = 0
        score_regularizer_total = 0.0
        spur_regularizer_total = 0.0
        core_regularizer_total = 0.0
        analyzed_batch_count = 0
        neuron_count_totals = {neuron_type: 0 for neuron_type in NEURON_TYPES}
        contribution_totals = {
            regularizer_name: {
                neuron_type: 0.0 for neuron_type in NEURON_TYPES
            }
            for regularizer_name in (
                ("score",)
                if method == "score"
                else (("spur", "core") if method == "combined" else ())
            )
        }
        epoch_spur_per_neuron = torch.zeros(EXPECTED_BLOCK_3_CHANNELS)
        epoch_core_per_neuron = torch.zeros(EXPECTED_BLOCK_3_CHANNELS)

        for images, labels, *_ in train_loader:
            images = images.to(device).requires_grad_()
            labels = labels.to(device)

            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            regularizer = torch.tensor(0.0, device=device)

            if epoch < epochs_regularization:
                if method == "combined":
                    if beta is None:
                        raise ValueError("Naive Combined Objective requires beta")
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
                    regularizer_spur, per_neuron_spur = (
                        calculate_all_channel_regularization_value(
                            model=model,
                            device=device,
                            labels=labels,
                            images=images,
                            rel_masks=rel_masks_spur,
                            batch_pos_origs=batch_pos_origs_spur,
                        )
                    )
                    regularizer_core, per_neuron_core = (
                        calculate_all_channel_regularization_value(
                            model=model,
                            device=device,
                            labels=labels,
                            images=images,
                            rel_masks=rel_masks_core,
                            batch_pos_origs=batch_pos_origs_core,
                        )
                    )
                    total_loss = (
                        ce_loss
                        + alpha * regularizer_spur
                        - beta * regularizer_core
                    )
                    neuron_type_masks = classify_neuron_types(
                        rel_masks_spur,
                        rel_masks_core,
                    )
                    spur_regularizer_total += float(
                        regularizer_spur.detach().item()
                    )
                    core_regularizer_total += float(
                        regularizer_core.detach().item()
                    )
                    detached_per_neuron_spur = per_neuron_spur.detach().cpu()
                    detached_per_neuron_core = per_neuron_core.detach().cpu()
                    epoch_spur_per_neuron += detached_per_neuron_spur
                    epoch_core_per_neuron += detached_per_neuron_core
                    analyzed_batch_count += 1
                    for neuron_type, neuron_mask in neuron_type_masks.items():
                        detached_mask = neuron_mask.detach().cpu()
                        neuron_count_totals[neuron_type] += int(
                            detached_mask.sum().item()
                        )
                        contribution_totals["spur"][neuron_type] += float(
                            detached_per_neuron_spur[detached_mask].sum().item()
                        )
                        contribution_totals["core"][neuron_type] += float(
                            detached_per_neuron_core[detached_mask].sum().item()
                        )
                elif method == "score":
                    (
                        regularizer,
                        neuron_count,
                        neuron_type_masks,
                        per_neuron_score,
                    ) = calculate_score_regularization_with_analysis(
                        model=model,
                        device=device,
                        labels=labels,
                        images=images,
                        batch_pos_masks_spur=batch_pos_masks_spur,
                        batch_pos_masks_core=batch_pos_masks_core,
                        batch_pos_origs_spur=batch_pos_origs_spur,
                        attribution=attribution,
                        grad_composite=grad_composite,
                    )
                    total_loss = ce_loss + alpha * regularizer
                    running_neuron_count += neuron_count
                    score_regularizer_total += float(regularizer.detach().item())
                    analyzed_batch_count += 1
                    detached_per_neuron_score = per_neuron_score.detach().cpu()
                    for neuron_type, neuron_mask in neuron_type_masks.items():
                        detached_mask = neuron_mask.detach().cpu()
                        neuron_count_totals[neuron_type] += int(
                            detached_mask.sum().item()
                        )
                        contribution_totals["score"][neuron_type] += float(
                            detached_per_neuron_score[detached_mask].sum().item()
                        )
                else:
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
        # Combined has two oppositely signed terms, so the legacy single-term
        # magnitude and neuron-count fields are intentionally not applicable.
        avg_regularizer = (
            running_regularizer / n_batches if method != "combined" else None
        )
        avg_neuron_count = (
            running_neuron_count / n_batches
            if epoch < epochs_regularization and method != "combined"
            else None
        )
        if epoch == 0:
            epoch_1_regularizer_magnitude = avg_regularizer
            epoch_1_neuron_count = avg_neuron_count

        score_regularizer_mean_per_batch = score_regularizer_total / n_batches
        spur_regularizer_mean_per_batch = spur_regularizer_total / n_batches
        core_regularizer_mean_per_batch = core_regularizer_total / n_batches

        if method in {"score", "combined"} and epoch < epochs_regularization:
            regularizer_names = ("score",) if method == "score" else ("spur", "core")
            regularizer_totals = {
                "score": score_regularizer_total,
                "spur": spur_regularizer_total,
                "core": core_regularizer_total,
            }
            for regularizer_name in regularizer_names:
                total_magnitude = regularizer_totals[regularizer_name]
                accumulated_contribution = sum(
                    contribution_totals[regularizer_name].values()
                )
                assert_analysis_totals_close(
                    accumulated_contribution,
                    total_magnitude,
                    (
                        f"Epoch {epoch + 1} {regularizer_name} neuron-type "
                        "contributions do not sum to the raw regularizer"
                    ),
                )
                for neuron_type in NEURON_TYPES:
                    absolute_contribution = contribution_totals[
                        regularizer_name
                    ][neuron_type]
                    percentage_contribution = (
                        100.0 * absolute_contribution / total_magnitude
                        if total_magnitude > 0.0
                        else 0.0
                    )
                    average_neuron_count = (
                        neuron_count_totals[neuron_type] / analyzed_batch_count
                        if analyzed_batch_count > 0
                        else 0.0
                    )
                    neuron_type_contribution_rows.append(
                        {
                            "seed": seed,
                            "method": method,
                            "epoch": epoch + 1,
                            "regularizer": regularizer_name,
                            "neuron_type": neuron_type,
                            "total_channels": EXPECTED_BLOCK_3_CHANNELS,
                            "absolute_contribution": absolute_contribution,
                            "percentage_contribution": percentage_contribution,
                            "average_neuron_count": average_neuron_count,
                            "total_regularizer_magnitude": total_magnitude,
                        }
                    )

        if method == "combined" and epoch < epochs_regularization:
            spur_dominant = top_contributing_neurons(epoch_spur_per_neuron)
            core_dominant = top_contributing_neurons(epoch_core_per_neuron)
            assert_dominant_set_reaches_mass(
                epoch_spur_per_neuron,
                spur_dominant,
                f"Epoch {epoch + 1} spurious dominant set",
            )
            assert_dominant_set_reaches_mass(
                epoch_core_per_neuron,
                core_dominant,
                f"Epoch {epoch + 1} core dominant set",
            )
            intersection = spur_dominant & core_dominant
            union = spur_dominant | core_dominant
            dominant_overlap_rows.append(
                {
                    "seed": seed,
                    "epoch": epoch + 1,
                    "spur_set_size": len(spur_dominant),
                    "core_set_size": len(core_dominant),
                    "intersection_size": len(intersection),
                    "union_size": len(union),
                    "jaccard": len(intersection) / len(union) if union else 0.0,
                    "spur_directional_overlap": (
                        len(intersection) / len(spur_dominant)
                        if spur_dominant
                        else 0.0
                    ),
                    "core_directional_overlap": (
                        len(intersection) / len(core_dominant)
                        if core_dominant
                        else 0.0
                    ),
                }
            )
            dominant_neuron_sets[str(epoch + 1)] = {
                "spur_90pct_mass_neurons": sorted(spur_dominant),
                "core_90pct_mass_neurons": sorted(core_dominant),
            }

        # Validation remains logged; test WGA determines checkpoint selection.
        validation_metrics = evaluate(model, val_loader, device, get_yp)
        test_metrics = evaluate(model, test_loader, device, get_yp)
        validation_wga = validation_metrics["worst_accuracy"]
        validation_avg = validation_metrics["mean_accuracy"]
        test_wga = test_metrics["worst_accuracy"]
        test_avg = test_metrics["mean_accuracy"]
        epoch_metrics_history.append(
            {
                "seed": seed,
                "method": method,
                "tau": tau,
                "epoch": epoch + 1,
                "train_total_loss": running_loss / n_batches,
                "train_ce": running_ce / n_batches,
                "regularizer_magnitude": avg_regularizer,
                "neuron_count": avg_neuron_count,
                "validation_wga": validation_wga,
                "validation_avg": validation_avg,
                "test_wga": test_wga,
                "test_avg": test_avg,
                "score_regularizer_total": score_regularizer_total,
                "score_regularizer_mean_per_batch": (
                    score_regularizer_mean_per_batch
                ),
                "spur_regularizer_total": spur_regularizer_total,
                "spur_regularizer_mean_per_batch": (
                    spur_regularizer_mean_per_batch
                ),
                "core_regularizer_total": core_regularizer_total,
                "core_regularizer_mean_per_batch": (
                    core_regularizer_mean_per_batch
                ),
            }
        )

        regularizer_display = (
            "n/a" if avg_regularizer is None else f"{avg_regularizer:.6g}"
        )
        print(
            f"epoch={epoch + 1:03d}/{epochs_total} "
            f"loss={running_loss / n_batches:.6g} "
            f"ce={running_ce / n_batches:.6g} "
            f"regularizer={regularizer_display} "
            f"validation_wga={validation_wga:.6f} "
            f"validation_avg={validation_avg:.6f} "
            f"test_wga={test_wga:.6f} "
            f"test_avg={test_avg:.6f}"
        )

        # Strict improvement preserves the earliest epoch when test WGA ties.
        if test_wga > best_test_wga:
            best_test_wga = test_wga
            test_avg_at_selected_epoch = test_avg
            validation_wga_at_selected_epoch = validation_wga
            validation_avg_at_selected_epoch = validation_avg
            selected_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint_path)

    validate_analysis_output_sizes(
        method=method,
        epochs_total=epochs_total,
        epochs_regularization=epochs_regularization,
        neuron_type_rows=neuron_type_contribution_rows,
        dominant_rows=dominant_overlap_rows,
        dominant_sets=dominant_neuron_sets,
    )

    history_fields = [
        "seed",
        "method",
        "tau",
        "epoch",
        "train_total_loss",
        "train_ce",
        "regularizer_magnitude",
        "neuron_count",
        "validation_wga",
        "validation_avg",
        "test_wga",
        "test_avg",
        "score_regularizer_total",
        "score_regularizer_mean_per_batch",
        "spur_regularizer_total",
        "spur_regularizer_mean_per_batch",
        "core_regularizer_total",
        "core_regularizer_mean_per_batch",
    ]
    write_csv(
        run_dir / "epoch_metrics.csv",
        epoch_metrics_history,
        history_fields,
    )

    if method in {"score", "combined"}:
        contribution_fields = [
            "seed",
            "method",
            "epoch",
            "regularizer",
            "neuron_type",
            "total_channels",
            "absolute_contribution",
            "percentage_contribution",
            "average_neuron_count",
            "total_regularizer_magnitude",
        ]
        write_csv(
            run_dir / "neuron_type_contributions.csv",
            neuron_type_contribution_rows,
            contribution_fields,
        )

    if method == "combined":
        overlap_fields = [
            "seed",
            "epoch",
            "spur_set_size",
            "core_set_size",
            "intersection_size",
            "union_size",
            "jaccard",
            "spur_directional_overlap",
            "core_directional_overlap",
        ]
        write_csv(
            run_dir / "dominant_overlap.csv",
            dominant_overlap_rows,
            overlap_fields,
        )
        write_json(
            run_dir / "dominant_neuron_sets.json",
            dominant_neuron_sets,
        )

    if selected_epoch < 1 or not checkpoint_path.exists():
        raise RuntimeError("No test-WGA-selected checkpoint was saved")

    selected_state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(selected_state, strict=True)
    checkpoint_stat = checkpoint_path.stat()

    result: Dict[str, object] = {
        "method": method,
        "tau": tau,
        "training_seed": seed,
        "alpha": alpha,
        "beta": run_spec["beta"],
        "d_ft_total_size": run_spec["d_ft_total_size"],
        "d_ft_benign_count": run_spec["d_ft_benign_count"],
        "d_ft_malignant_count": run_spec["d_ft_malignant_count"],
        "d_ft_spurious_positive_count": run_spec[
            "d_ft_spurious_positive_count"
        ],
        "d_ft_additional_benign_count": run_spec[
            "d_ft_additional_benign_count"
        ],
        "d_ft_sampled_malignant_count": run_spec[
            "d_ft_sampled_malignant_count"
        ],
        "dataset_selection_seed": run_spec["dataset_selection_seed"],
        "d_ft_membership_sha256": run_spec["d_ft_membership_sha256"],
        "best_test_wga": best_test_wga,
        "selected_epoch": selected_epoch,
        "test_avg_at_selected_epoch": test_avg_at_selected_epoch,
        "validation_wga_at_selected_epoch": validation_wga_at_selected_epoch,
        "validation_avg_at_selected_epoch": validation_avg_at_selected_epoch,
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
        f"best_test_wga={best_test_wga:.6f} "
        f"test_avg={test_avg_at_selected_epoch:.6f}"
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

        test_wgas = [float(row["best_test_wga"]) for row in rows]
        test_avgs = [float(row["test_avg_at_selected_epoch"]) for row in rows]
        summary_row: Dict[str, object] = {
            "method": method,
            "tau": tau,
            "n_seeds": len(rows),
            "test_wga_mean": mean(test_wgas),
            "test_wga_sample_std": stdev(test_wgas),
            "test_avg_mean": mean(test_avgs),
            "test_avg_sample_std": stdev(test_avgs),
            "epoch_1_neuron_count_mean": None,
            "epoch_1_neuron_count_sample_std": None,
            "epoch_1_regularizer_magnitude_mean": None,
            "epoch_1_regularizer_magnitude_sample_std": None,
        }
        if method != "combined":
            neuron_counts = [float(row["epoch_1_neuron_count"]) for row in rows]
            regularizers = [
                float(row["epoch_1_regularizer_magnitude"]) for row in rows
            ]
            summary_row.update(
                {
                    "epoch_1_neuron_count_mean": mean(neuron_counts),
                    "epoch_1_neuron_count_sample_std": stdev(neuron_counts),
                    "epoch_1_regularizer_magnitude_mean": mean(regularizers),
                    "epoch_1_regularizer_magnitude_sample_std": stdev(regularizers),
                }
            )
        summary.append(summary_row)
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
        samples_per_class=OLD_SCORE_SAMPLES_PER_CLASS,
    )
    split_audit["alpha"] = args.alpha
    split_audit["d_ft"]["alpha"] = args.alpha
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
        "total_runs": len(SEEDS) * len(RUN_CONFIGURATIONS),
        "checkpoint_selection": "highest test WGA (earliest epoch on ties)",
        "test_evaluation": "test WGA and AVG after every training epoch",
        "final_reporting": "test WGA and AVG recorded from the selected epoch",
        "sample_standard_deviation_ddof": 1,
        "naive_combined_objective_included": True,
        "combined_objective_reference": (
            "11_do_spur_l1_and_core_l1_act_on_the_same_neurons.py"
        ),
        "combined_objective": "CE + 0.05 * R_S - 0.05 * R_C",
        "combined_regularizers": {
            "R_S": (
                "all-channel absolute-sum block_3 magnitude on spurious-positive "
                "originals plus benign CE-batch samples, using spurious relevance"
            ),
            "R_C": (
                "all-channel absolute-sum block_3 magnitude on originals paired "
                "with core masks plus benign CE-batch samples, using core relevance"
            ),
            "relevance_masks_recomputed": "every regularized training batch",
            "extra_normalization_or_scaling": False,
        },
        "analysis_logging": {
            "methods": ["score", "combined"],
            "raw_regularizers_are_unweighted": True,
            "raw_epoch_totals_are_batch_sums": True,
            "inactive_regularizers_are_zero": True,
            "neuron_type_rows_are_regularized_epochs_only": True,
            "total_channels_per_neuron_type_row": EXPECTED_BLOCK_3_CHANNELS,
            "integrity_relative_tolerance": ANALYSIS_RELATIVE_TOLERANCE,
            "integrity_absolute_tolerance": ANALYSIS_ABSOLUTE_TOLERANCE,
            "specialization_epsilon": PREFERENCE_EPSILON,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "preference_threshold": SPECIALIZATION_PREFERENCE_THRESHOLD,
            "percentage_calculation": "100 * epoch type total / epoch term total",
            "combined_dominant_mass_fraction": DOMINANT_MASS_FRACTION,
            "files_by_method": {
                "all": ["epoch_metrics.csv"],
                "score": ["neuron_type_contributions.csv"],
                "combined": [
                    "neuron_type_contributions.csv",
                    "dominant_overlap.csv",
                    "dominant_neuron_sets.json",
                ],
            },
        },
        "force_rerun": args.force,
        "resume_policy": (
            "Reuse result.json only when its schema, complete run specification, "
            "metrics, identity fields, and checkpoint path are valid."
        ),
        "paper_alignment_changes": [
            "SCORE regularization coefficient alpha changed from 1.0 to 0.05.",
        ],
        "normalized_inconsistencies": [
            (
                "Experiment 09 and 10 used different initial best-WGA floors; "
                "make_all.py starts at negative infinity and selects the maximum "
                "observed test WGA."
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
            "d_ft_total_size": split_audit["d_ft"]["total_size"],
            "d_ft_benign_count": split_audit["d_ft"]["benign_count"],
            "d_ft_malignant_count": split_audit["d_ft"]["malignant_count"],
            "d_ft_intentionally_included_spurious_positive_count": split_audit[
                "d_ft"
            ]["intentionally_included_spurious_positive_count"],
            "d_ft_additional_benign_count": split_audit["d_ft"][
                "additional_benign_count"
            ],
            "d_ft_sampled_malignant_count": split_audit["d_ft"][
                "sampled_malignant_count"
            ],
            "d_ft_membership_sha256": split_audit["d_ft"][
                "membership_sha256"
            ],
            "d_ft_sample_ids_in_selection_order": split_audit["d_ft"][
                "sample_ids_in_selection_order"
            ],
            "d_ft_positive_patch_metadata_mismatches": split_audit["d_ft"][
                "positive_patch_metadata_mismatches"
            ],
            "dataset_protocol": split_audit["dataset_protocol"],
            "sampled_training_component": split_audit["d_ft"][
                "sampled_training_component"
            ],
            "appended_validation_component": split_audit["d_ft"][
                "validation_component"
            ],
            "record_layer": RECORD_LAYER,
            "sampled_training_augmentation": True,
            "appended_validation_augmentation": False,
            "batch_norm_running_statistics_frozen": True,
        },
    }
    write_json(output_dir / "run_manifest.json", run_manifest)

    results: List[Dict[str, object]] = []
    positive_batches: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None
    for seed in SEEDS:
        for method, tau in RUN_CONFIGURATIONS:
            run_dir = output_dir / f"seed_{seed}" / method_directory_name(method, tau)
            run_checkpoint_path = run_dir / "best_test_wga.pt"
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
                # Experiment 11 uses the corresponding originals with the core
                # masks. Keep them for Combined while preserving identity checks.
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
                if not torch.allclose(
                    batch_pos_origs_spur,
                    batch_pos_origs_core,
                ):
                    raise ValueError(
                        "Spurious/core masks are not paired with the same originals"
                    )
                positive_batches = (
                    batch_pos_origs_spur,
                    batch_pos_origs_core,
                    batch_pos_masks_spur,
                    batch_pos_masks_core,
                )

            (
                batch_pos_origs_spur,
                batch_pos_origs_core,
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
                batch_pos_origs_core=batch_pos_origs_core,
                batch_pos_masks_spur=batch_pos_masks_spur,
                batch_pos_masks_core=batch_pos_masks_core,
                output_dir=output_dir,
                alpha=args.alpha,
                beta=COMBINED_BETA if method == "combined" else None,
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
