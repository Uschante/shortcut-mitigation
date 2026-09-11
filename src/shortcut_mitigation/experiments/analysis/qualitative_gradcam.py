"""Compare Grad-CAM maps on shortcut-conflicting ISIC test samples.

The script uses the same model construction and evaluation preprocessing as the
training code. It selects two benign/no-patch and two malignant/patch samples,
preferring examples where ERM is wrong and both SCORE variants are correct.

Example
-------
python src/shortcut_mitigation/experiments/analysis/qualitative_gradcam.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
from torch.utils.data import DataLoader

from shortcut_mitigation.dataset.isic import ISICDataset, get_transform
from shortcut_mitigation.helper import InspectionLayer, load_config
from shortcut_mitigation.timm_resnet import get_resnet50

CLASS_NAMES = {0: "benign", 1: "malignant"}
PATCH_NAMES = {0: "no patch", 1: "patch"}
CONFLICT_GROUPS = ((0, 0), (1, 1))
MODEL_SPECS = {
    "baseline": {
        "title": "ResNet50 baseline",
        "default_checkpoint": "models/isic_resnet50_a1_in1k_lr0.001_balance-none.pt",
    },
    "score": {
        "title": "SCORE",
        "default_checkpoint": "models/SCORE/09_what_score_suppresses.pt",
    },
    "selective_score": {
        "title": "Selective SCORE (tau=0.20)",
        "default_checkpoint": "models/SCORE/10_preference_threshold_sweep_0.2_threshold.pt",
    },
}
SELECTION_CRITERIA = (
    "baseline_wrong_score_correct_selective_correct",
    "baseline_wrong_at_least_one_mitigation_correct",
    "both_mitigation_correct",
    "at_least_one_mitigation_correct",
    "baseline_wrong",
    "no_prediction_constraint",
)
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", default="configs/resnet50.yaml")
    parser.add_argument("--baseline-checkpoint", default=MODEL_SPECS["baseline"]["default_checkpoint"])
    parser.add_argument("--score-checkpoint", default=MODEL_SPECS["score"]["default_checkpoint"])
    parser.add_argument(
        "--selective-score-checkpoint",
        default=MODEL_SPECS["selective_score"]["default_checkpoint"],
    )
    parser.add_argument("--data-dir", default=None, help="Override data_path from the config.")
    parser.add_argument("--output-dir", default="outputs/qualitative_gradcam")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="Default: cuda when available, otherwise cpu.")
    parser.add_argument("--seed", type=int, default=5555)
    parser.add_argument("--overlay-image-weight", type=float, default=0.55)
    return parser.parse_args()


def resolve_existing(path: str | Path, description: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def build_models(
    model_name: str,
    checkpoint_paths: dict[str, Path],
    device: torch.device,
) -> dict[str, torch.nn.Module]:
    models = {}
    for key, checkpoint_path in checkpoint_paths.items():
        print(f"Loading {MODEL_SPECS[key]['title']}: {checkpoint_path}")
        model = get_resnet50(
            model_name=model_name,
            ckpt_path=str(checkpoint_path),
            num_classes=2,
        ).to(device)
        model.eval()
        if not isinstance(model.block_3, InspectionLayer):
            raise TypeError(f"Expected block_3 to be InspectionLayer, got {type(model.block_3)}")
        models[key] = model
    return models


def predict_test_set(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    probabilities = []
    with torch.inference_mode():
        for images, *_ in loader:
            logits = model(images.to(device, non_blocking=True))
            probs = logits.softmax(dim=1)
            probabilities.append(probs.cpu())
            predictions.append(probs.argmax(dim=1).cpu())
    return torch.cat(predictions).numpy(), torch.cat(probabilities).numpy()


def matches_criterion(
    criterion: str,
    ground_truth: int,
    baseline_pred: int,
    score_pred: int,
    selective_pred: int,
) -> bool:
    baseline_wrong = baseline_pred != ground_truth
    score_correct = score_pred == ground_truth
    selective_correct = selective_pred == ground_truth
    conditions = {
        "baseline_wrong_score_correct_selective_correct": (
            baseline_wrong and score_correct and selective_correct
        ),
        "baseline_wrong_at_least_one_mitigation_correct": (
            baseline_wrong and (score_correct or selective_correct)
        ),
        "both_mitigation_correct": score_correct and selective_correct,
        "at_least_one_mitigation_correct": score_correct or selective_correct,
        "baseline_wrong": baseline_wrong,
        "no_prediction_constraint": True,
    }
    return conditions[criterion]


def select_samples(
    dataset: ISICDataset,
    all_predictions: dict[str, np.ndarray],
    seed: int,
    per_group: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    selected = []
    report: dict[str, Any] = {
        "preferred_criterion": SELECTION_CRITERIA[0],
        "random_seed": seed,
        "sampling": "uniform without replacement within the first tier containing enough samples",
        "groups": {},
    }

    for ground_truth, patch in CONFLICT_GROUPS:
        candidates = np.flatnonzero(
            (dataset.y_array == ground_truth) & (dataset.p_array == patch)
        ).tolist()
        candidates_by_criterion = {name: [] for name in SELECTION_CRITERIA}
        for index in candidates:
            for criterion in SELECTION_CRITERIA:
                if matches_criterion(
                    criterion,
                    ground_truth,
                    int(all_predictions["baseline"][index]),
                    int(all_predictions["score"][index]),
                    int(all_predictions["selective_score"][index]),
                ):
                    candidates_by_criterion[criterion].append(index)

        selected_criterion = next(
            (
                criterion
                for criterion in SELECTION_CRITERIA
                if len(candidates_by_criterion[criterion]) >= per_group
            ),
            None,
        )
        if selected_criterion is None:
            raise RuntimeError(
                f"No single selection tier contains {per_group} candidates for "
                f"y={ground_truth}, patch={patch}."
            )
        chosen_indices = rng.choice(
            candidates_by_criterion[selected_criterion],
            size=per_group,
            replace=False,
        ).tolist()

        group_name = f"{CLASS_NAMES[ground_truth]}_{PATCH_NAMES[patch].replace(' ', '_')}"
        report["groups"][group_name] = {
            "ground_truth": ground_truth,
            "patch": patch,
            "candidate_count": len(candidates),
            "criterion_counts": {
                criterion: len(indices)
                for criterion, indices in candidates_by_criterion.items()
            },
            "selected_criterion": selected_criterion,
            "selected_dataset_indices": chosen_indices,
            "relaxation_required": selected_criterion != SELECTION_CRITERIA[0],
            "skipped_insufficient_tiers": [
                {
                    "criterion": criterion,
                    "candidate_count": len(candidates_by_criterion[criterion]),
                    "required_count": per_group,
                }
                for criterion in SELECTION_CRITERIA[
                    : SELECTION_CRITERIA.index(selected_criterion)
                ]
            ],
        }

        for index in chosen_indices:
            filename = str(dataset.filename_array[index])
            selected.append(
                {
                    "dataset_index": index,
                    "isic_id": filename,
                    "ground_truth": ground_truth,
                    "ground_truth_name": CLASS_NAMES[ground_truth],
                    "patch": patch,
                    "patch_name": PATCH_NAMES[patch],
                    "conflict_group": group_name,
                    "selection_criterion": selected_criterion,
                    "selection_tier": SELECTION_CRITERIA.index(selected_criterion),
                }
            )

    return selected, report


def denormalize(image: torch.Tensor) -> np.ndarray:
    array = image.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(array * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)


def prediction_fields(
    sample: dict[str, Any],
    model_key: str,
    all_predictions: dict[str, np.ndarray],
    all_probabilities: dict[str, np.ndarray],
) -> dict[str, Any]:
    index = sample["dataset_index"]
    ground_truth = sample["ground_truth"]
    predicted = int(all_predictions[model_key][index])
    return {
        f"{model_key}_predicted_class": predicted,
        f"{model_key}_predicted_name": CLASS_NAMES[predicted],
        f"{model_key}_predicted_probability": float(all_probabilities[model_key][index, predicted]),
        f"{model_key}_ground_truth_probability": float(
            all_probabilities[model_key][index, ground_truth]
        ),
        f"{model_key}_correct": predicted == ground_truth,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_individual_image(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(np.uint8(np.clip(rgb, 0.0, 1.0) * 255.0)).save(path)


def validate_spatial_target(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_batch: torch.Tensor,
    target_classes: list[int],
) -> dict[str, Any]:
    """Confirm that a target layer exposes spatial activations and usable gradients."""
    captured: dict[str, torch.Tensor] = {}

    def capture(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Grad-CAM target produced {type(output)}, not a tensor.")
        captured["activation"] = output.detach()
        if not output.requires_grad:
            raise RuntimeError("Grad-CAM target activation does not require gradients.")
        output.register_hook(lambda gradient: captured.update(gradient=gradient.detach()))

    handle = target_layer.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_batch)
        class_indices = torch.as_tensor(
            target_classes,
            device=logits.device,
            dtype=torch.long,
        ).unsqueeze(1)
        logits.gather(1, class_indices).sum().backward()
    finally:
        handle.remove()

    activation = captured.get("activation")
    gradient = captured.get("gradient")
    if activation is None or gradient is None:
        raise RuntimeError("The target-layer hooks did not capture activations and gradients.")
    if activation.ndim != 4 or min(activation.shape[-2:]) <= 1:
        raise RuntimeError(
            f"Grad-CAM requires a spatial BCHW activation; received {tuple(activation.shape)}."
        )
    if gradient.shape != activation.shape:
        raise RuntimeError(
            f"Activation/gradient shapes differ: {tuple(activation.shape)} vs "
            f"{tuple(gradient.shape)}."
        )
    if not torch.isfinite(activation).all() or not torch.isfinite(gradient).all():
        raise RuntimeError("Target-layer activations or gradients contain non-finite values.")
    nonzero_fraction = float((gradient != 0).float().mean().item())
    gradient_abs_max = float(gradient.abs().max().item())
    if gradient_abs_max == 0.0:
        raise RuntimeError("Target-layer gradients are identically zero.")

    model.zero_grad(set_to_none=True)
    return {
        "activation_shape": list(activation.shape),
        "gradient_shape": list(gradient.shape),
        "gradient_abs_max": gradient_abs_max,
        "gradient_nonzero_fraction": nonzero_fraction,
    }


def choose_gradcam_target_layers(
    models: dict[str, torch.nn.Module],
    input_batch: torch.Tensor,
    target_classes: list[int],
) -> tuple[str, dict[str, torch.nn.Module], dict[str, dict[str, Any]]]:
    """Use block_3, or its identical layer4[-1] input if identity hooks fail."""
    block_diagnostics: dict[str, dict[str, Any]] = {}
    block_error: Exception | None = None
    for model_key, model in models.items():
        try:
            block_diagnostics[model_key] = validate_spatial_target(
                model, model.block_3, input_batch, target_classes
            )
        except (RuntimeError, TypeError) as error:
            block_error = error
            break

    if block_error is None:
        return (
            "block_3",
            {model_key: model.block_3 for model_key, model in models.items()},
            block_diagnostics,
        )

    print(
        "block_3 was unsuitable for Grad-CAM hooks; validating layer4[-1], the final "
        f"residual/convolutional block whose output feeds block_3. Reason: {block_error}"
    )
    final_block_diagnostics = {}
    for model_key, model in models.items():
        final_block_diagnostics[model_key] = validate_spatial_target(
            model, model.layer4[-1], input_batch, target_classes
        )
    return (
        "layer4[-1] (fallback: final block output directly feeding block_3)",
        {model_key: model.layer4[-1] for model_key, model in models.items()},
        final_block_diagnostics,
    )


def make_comparison_figure(
    output_dir: Path,
    rows: list[dict[str, Any]],
    inputs_rgb: list[np.ndarray],
    overlays: dict[str, list[np.ndarray]],
    target_slug: str,
    target_description: str,
    target_layer_name: str,
) -> None:
    model_keys = list(MODEL_SPECS)
    figure, axes = plt.subplots(len(rows), 4, figsize=(14.0, 13.2), dpi=160)
    column_titles = ["Input"] + [MODEL_SPECS[key]["title"] for key in model_keys]

    for column, title in enumerate(column_titles):
        figure.text(
            0.135 + column * 0.241,
            0.965,
            title,
            ha="center",
            va="top",
            fontsize=14,
            fontweight="bold",
        )

    for row_index, (row, input_rgb) in enumerate(zip(rows, inputs_rgb)):
        axes[row_index, 0].imshow(input_rgb)
        axes[row_index, 0].set_title(
            f"GT: {row['ground_truth_name']} | {row['patch_name']}",
            fontsize=10,
            pad=5,
        )
        axes[row_index, 0].set_ylabel(
            f"{row_index + 1}. {Path(row['isic_id']).stem}",
            fontsize=10,
            fontweight="bold",
        )

        for model_column, model_key in enumerate(model_keys, start=1):
            axes[row_index, model_column].imshow(overlays[model_key][row_index])
            predicted_name = row[f"{model_key}_predicted_name"]
            predicted_probability = row[f"{model_key}_predicted_probability"]
            gt_probability = row[f"{model_key}_ground_truth_probability"]
            correctness = "correct" if row[f"{model_key}_correct"] else "wrong"
            axes[row_index, model_column].set_title(
                f"Pred: {predicted_name} ({predicted_probability:.3f}) [{correctness}]\n"
                f"p(GT)={gt_probability:.3f}",
                fontsize=9,
                pad=5,
            )

        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

    figure.suptitle(
        "Grad-CAM on shortcut-conflicting ISIC test samples\n"
        f"Target: {target_description} | Layer: {target_layer_name}",
        fontsize=15,
        y=0.997,
    )
    figure.subplots_adjust(left=0.065, right=0.995, bottom=0.015, top=0.925, wspace=0.08, hspace=0.24)
    figure.savefig(
        output_dir / f"gradcam_{target_slug}_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    figure.savefig(
        output_dir / f"gradcam_{target_slug}_comparison.pdf",
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.overlay_image_weight <= 1.0:
        raise ValueError("--overlay-image-weight must be in [0, 1].")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config_path = resolve_existing(args.config_file, "Config")
    config = load_config(str(config_path))
    data_dir = resolve_existing(args.data_dir or config["data_path"], "ISIC data directory")
    checkpoint_paths = {
        "baseline": resolve_existing(args.baseline_checkpoint, "Baseline checkpoint"),
        "score": resolve_existing(args.score_checkpoint, "SCORE checkpoint"),
        "selective_score": resolve_existing(
            args.selective_score_checkpoint, "Selective SCORE checkpoint"
        ),
    }

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}. "
            "Choose a new --output-dir."
        )

    eval_transform = get_transform(
        target_resolution=(224, 224),
        train=False,
        augment_data=False,
    )
    test_dataset = ISICDataset(str(data_dir), split="test", transform=eval_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    models = build_models(config["model_name"], checkpoint_paths, device)

    all_predictions = {}
    all_probabilities = {}
    for key, model in models.items():
        print(f"Predicting test set with {MODEL_SPECS[key]['title']}...")
        all_predictions[key], all_probabilities[key] = predict_test_set(
            model, test_loader, device
        )

    selected, selection_report = select_samples(
        test_dataset, all_predictions, seed=args.seed
    )
    rows = []
    for order, sample in enumerate(selected, start=1):
        row = {"sample_order": order, **sample}
        for model_key in MODEL_SPECS:
            row.update(
                prediction_fields(sample, model_key, all_predictions, all_probabilities)
            )
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=False)
    individual_dir = output_dir / "individual"
    individual_dir.mkdir()
    write_csv(output_dir / "predictions.csv", rows)

    selected_payload = {
        "method": {
            "split": "test (metadata split == 2)",
            "class_encoding": CLASS_NAMES,
            "patch_encoding": PATCH_NAMES,
            "target_layer": "block_3 (InspectionLayer after layer4)",
            "preprocessing": "Resize((256, 256)), CenterCrop((224, 224)), ToTensor(), "
            "Normalize(ImageNet mean/std)",
            "selection_order": list(SELECTION_CRITERIA),
            "sampling_within_tier": "uniform without replacement using the fixed random seed",
            "seed": args.seed,
            "device": str(device),
        },
        "paths": {
            "config": str(config_path),
            "data_dir": str(data_dir),
            "checkpoints": {key: str(path) for key, path in checkpoint_paths.items()},
        },
        "selection_report": selection_report,
        "samples": rows,
    }

    selected_tensors = []
    inputs_rgb = []
    for row in rows:
        image, ground_truth, _, patch, index = test_dataset[row["dataset_index"]]
        if int(ground_truth) != row["ground_truth"] or int(patch) != row["patch"]:
            raise RuntimeError("Selected metadata no longer matches the dataset item.")
        if int(index) != row["dataset_index"]:
            raise RuntimeError("Dataset returned an unexpected sample index.")
        selected_tensors.append(image)
        input_rgb = denormalize(image)
        inputs_rgb.append(input_rgb)
        save_individual_image(
            individual_dir / f"{row['sample_order']:02d}_{Path(row['isic_id']).stem}_input.png",
            input_rgb,
        )

    input_batch = torch.stack(selected_tensors).to(device)
    ground_truth_classes = [row["ground_truth"] for row in rows]
    target_layer_name, target_layers, layer_diagnostics = choose_gradcam_target_layers(
        models,
        input_batch,
        ground_truth_classes,
    )
    selected_payload["method"]["target_layer"] = target_layer_name
    selected_payload["method"]["target_layer_validation"] = layer_diagnostics
    selected_payload["method"]["gradcam_targets"] = {
        "ground_truth_target": "the sample ground-truth class, identical across models",
        "predicted_class_target": "each model's own predicted class",
    }
    with (output_dir / "selected_samples.json").open("x", encoding="utf-8") as handle:
        json.dump(selected_payload, handle, indent=2)

    target_modes = {
        "ground_truth_target": {
            "description": "ground-truth class",
            "classes": {
                model_key: ground_truth_classes for model_key in MODEL_SPECS
            },
        },
        "predicted_class_target": {
            "description": "each model's predicted class",
            "classes": {
                model_key: [
                    row[f"{model_key}_predicted_class"] for row in rows
                ]
                for model_key in MODEL_SPECS
            },
        },
    }

    for target_slug, target_mode in target_modes.items():
        overlays: dict[str, list[np.ndarray]] = {key: [] for key in MODEL_SPECS}
        for model_key, model in models.items():
            target_classes = target_mode["classes"][model_key]
            targets = [ClassifierOutputTarget(class_id) for class_id in target_classes]
            print(
                f"Computing {target_layer_name} Grad-CAM for "
                f"{MODEL_SPECS[model_key]['title']} with {target_mode['description']} targets..."
            )
            with GradCAM(model=model, target_layers=[target_layers[model_key]]) as cam:
                grayscale_cams = cam(input_tensor=input_batch, targets=targets)
            if grayscale_cams.shape != (len(rows), 224, 224):
                raise RuntimeError(f"Unexpected Grad-CAM shape: {grayscale_cams.shape}")
            for row_index, (row, input_rgb, grayscale_cam) in enumerate(
                zip(rows, inputs_rgb, grayscale_cams)
            ):
                overlay = show_cam_on_image(
                    input_rgb,
                    grayscale_cam,
                    use_rgb=True,
                    image_weight=args.overlay_image_weight,
                )
                overlay_float = overlay.astype(np.float32) / 255.0
                overlays[model_key].append(overlay_float)
                save_individual_image(
                    individual_dir
                    / (
                        f"{row_index + 1:02d}_{Path(row['isic_id']).stem}_"
                        f"{model_key}_{target_slug}_gradcam.png"
                    ),
                    overlay_float,
                )

        make_comparison_figure(
            output_dir,
            rows,
            inputs_rgb,
            overlays,
            target_slug,
            target_mode["description"],
            target_layer_name,
        )

    report_lines = [
        "Shortcut-conflicting sample selection",
        "=====================================",
        f"Preferred criterion: {SELECTION_CRITERIA[0]}",
        "",
    ]
    for group_name, group_report in selection_report["groups"].items():
        report_lines.extend(
            [
                group_name,
                f"  candidates: {group_report['candidate_count']}",
                (
                    f"  preferred candidates: "
                    f"{group_report['criterion_counts'][SELECTION_CRITERIA[0]]}"
                ),
                f"  selected criterion: {group_report['selected_criterion']}",
                (
                    f"  relaxation required: "
                    f"{group_report['relaxation_required']}"
                ),
                "",
            ]
        )
    (output_dir / "selection_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))
    print(f"Saved analysis to: {output_dir}")


if __name__ == "__main__":
    main()
