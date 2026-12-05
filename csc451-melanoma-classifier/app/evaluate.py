"""Evaluate a saved checkpoint once on the patient-disjoint test split."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from labels import CLASS_NAMES
from model import build_model, load_model
from train import ReviewedImages, baseline_metrics, classification_metrics, load_splits


FINE_TUNED_PREFIXES = ("layer4.", "fc.")


def _verify_layer4_run(network, initial_weights):
    try:
        pretrained = torch.load(initial_weights, weights_only=True, map_location="cpu")
        if not isinstance(pretrained, dict):
            raise ValueError("Expected a ResNet-18 state dictionary for the initial weights.")
        reference = build_model()
        result = reference.load_state_dict(
            {name: tensor for name, tensor in pretrained.items() if not name.startswith("fc.")},
            strict=False,
        )
    except (AttributeError, EOFError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError("Could not read the initial ResNet-18 weights.") from error
    if set(result.missing_keys) != {"fc.weight", "fc.bias"} or result.unexpected_keys:
        raise ValueError("The initial weights must contain the complete ResNet-18 backbone.")

    initial = reference.state_dict()
    state = network.state_dict()
    frozen = [name for name in state if not name.startswith(FINE_TUNED_PREFIXES)]
    if not all(torch.equal(state[name], initial[name]) for name in frozen):
        raise ValueError("A frozen backbone tensor differs from the initial weights.")
    if not any(not torch.equal(tensor, initial[name]) for name, tensor in state.items()
               if name.startswith("layer4.") and tensor.is_floating_point()):
        raise ValueError("The final residual stage matches the initial weights.")
    return {
        "verified_frozen_tensors": len(frozen),
        "fine_tuned_parameters": sum(
            parameter.numel() for name, parameter in network.named_parameters()
            if name.startswith(FINE_TUNED_PREFIXES)
        ),
    }


def per_class_metrics(actual, predicted):
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    return {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                   "support": int(support[i])} for i, name in enumerate(CLASS_NAMES)}


def evaluate(checkpoint, manifest, initial_weights=None, predictions=None, baselines=False, fresh=False):
    # A fresh-data manifest holds only "test" rows, so it skips the train/val class checks.
    splits = load_splits(manifest, required=() if fresh else ("train", "val"))
    test = splits["test"]
    if {sample.label for sample in test} != set(range(len(CLASS_NAMES))):
        raise ValueError("The test split must contain all five classes.")
    network = load_model(checkpoint)
    verification = _verify_layer4_run(network, initial_weights) if initial_weights else {}

    by_class = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    actual, predicted, rows = [], [], []
    top3_hits = 0
    loss = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for images, labels in DataLoader(ReviewedImages(test), batch_size=16):
            logits = network(images)
            if not torch.isfinite(logits).all():
                raise ValueError("The checkpoint produced non-finite test scores.")
            scores, indices = logits.softmax(dim=1).topk(3, dim=1)
            choices = indices[:, 0].tolist()
            rows.extend(zip(scores.tolist(), indices.tolist()))
            loss += loss_fn(logits, labels).item()
            top3_hits += indices.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
            batch_labels = labels.tolist()
            actual.extend(batch_labels)
            predicted.extend(choices)
            for label, guess in zip(batch_labels, choices, strict=True):
                by_class[label][guess] += 1

    if predictions is not None:
        root = manifest.parent.resolve()
        with predictions.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("relative_path", "actual", "predicted", "confidence", "top3"))
            for example, (top_scores, top_indices) in zip(test, rows, strict=True):
                writer.writerow((
                    example.path.relative_to(root).as_posix(), CLASS_NAMES[example.label],
                    CLASS_NAMES[top_indices[0]], f"{top_scores[0]:.4f}",
                    "; ".join(f"{CLASS_NAMES[i]} {score:.3f}" for i, score in zip(top_indices, top_scores)),
                ))

    return {
        "purpose": "Held-out evaluation on the supplied patient-disjoint manifest",
        "split_counts": {split: len(records) for split, records in splits.items()},
        "class_names": list(CLASS_NAMES),
        "holdout": {
            **classification_metrics(actual, predicted),
            "loss": loss / len(test),
            "correct_top1": sum(right == guess for right, guess in zip(actual, predicted, strict=True)),
            "correct_top3": top3_hits,
            "top3_accuracy": top3_hits / len(test),
            "confusion_matrix_actual_rows": by_class,
            "per_class": per_class_metrics(actual, predicted),
        },
        **({"baselines_on_test": baseline_metrics(splits["train"], test)} if baselines else {}),
        "checkpoint_validation_metrics": network.validation_metrics,
        **verification,
        "total_parameters": sum(parameter.numel() for parameter in network.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSON results file")
    parser.add_argument(
        "--initial-weights", type=Path,
        help="Verify the layer4 pilot against the original ImageNet ResNet-18 weights",
    )
    parser.add_argument("--predictions", type=Path, help="New CSV of per-image predictions for error analysis")
    parser.add_argument("--baselines", action="store_true", help="Fit baselines on train, score them on test")
    parser.add_argument("--fresh", action="store_true", help="Manifest holds only new test images")
    args = parser.parse_args()
    try:
        for path in (args.output, args.predictions):
            if path is not None and path.exists():
                raise FileExistsError(f"Evaluation output already exists at {path}.")
        report = evaluate(args.checkpoint, args.manifest, args.initial_weights,
                          args.predictions, args.baselines, args.fresh)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    except (csv.Error, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
