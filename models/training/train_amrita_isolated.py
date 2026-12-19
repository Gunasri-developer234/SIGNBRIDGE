import copy
import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.models import TemporalGRUClassifier, TemporalStatisticsClassifier


DATA_DIR = PROJECT_ROOT / "datasets" / "processed" / "amrita_isolated_sequences"
MODEL_DIR = PROJECT_ROOT / "models" / "saved_models"
RESULT_ROOT = PROJECT_ROOT / "results" / "amrita_isolated"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_EPOCHS = 40
PATIENCE = 8
BATCH_SIZE = 32


def set_seed():
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def class_stratified_split(labels: np.ndarray):
    rng = np.random.default_rng(SEED)
    train_indices, validation_indices, test_indices = [], [], []
    for label in sorted(set(labels.tolist())):
        indices = np.flatnonzero(labels == label)
        indices = rng.permutation(indices)
        if len(indices) < 3:
            raise ValueError(f"Not enough videos for class {label!r}.")
        test_count = max(1, round(len(indices) * 0.15))
        validation_count = max(1, round(len(indices) * 0.15))
        train_count = len(indices) - test_count - validation_count
        if train_count < 1:
            raise ValueError(f"Not enough training videos for class {label!r}.")
        train_indices.extend(indices[:train_count])
        validation_indices.extend(
            indices[train_count : train_count + validation_count]
        )
        test_indices.extend(indices[train_count + validation_count :])
    return tuple(
        np.asarray(indices, dtype=np.int64)
        for indices in (
            rng.permutation(train_indices),
            rng.permutation(validation_indices),
            rng.permutation(test_indices),
        )
    )


def make_model(name: str, class_count: int):
    if name == "GRU":
        return TemporalGRUClassifier(261, 64, class_count, 0.35)
    if name == "Temporal statistics":
        return TemporalStatisticsClassifier(261, 128, class_count, 0.4)
    raise ValueError(f"Unknown architecture: {name}")


def augment_landmarks(batch: torch.Tensor) -> torch.Tensor:
    augmented = batch.clone()
    flags = batch[:, :, 258:261]
    blocks = ((0, 132, 0), (132, 195, 1), (195, 258, 2))
    for start, end, flag_index in blocks:
        noise = torch.randn_like(augmented[:, :, start:end]) * 0.008
        augmented[:, :, start:end] += noise * flags[:, :, flag_index : flag_index + 1]
    return augmented


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    predictions, targets = [], []
    for features, labels in loader:
        features, labels = features.to(DEVICE), labels.to(DEVICE)
        if training:
            features = augment_landmarks(features)
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())
    return total_loss / len(loader.dataset), accuracy_score(targets, predictions)


def train_candidate(name, arrays, class_weights, classes):
    train_x, val_x, _, train_y, val_y, _ = arrays
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    model = make_model(name, len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    best_state, patience_counter, history = None, 0, []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, criterion
        )
        scheduler.step(validation_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"{name} epoch {epoch:02d}: "
            f"train_acc={train_accuracy:.4f}, "
            f"val_acc={validation_accuracy:.4f}, "
            f"val_loss={validation_loss:.4f}",
            flush=True,
        )

        improved = (
            validation_accuracy > best_accuracy
            or (
                validation_accuracy == best_accuracy
                and validation_loss < best_loss
            )
        )
        if improved:
            best_accuracy = validation_accuracy
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"{name} did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return {
        "name": name,
        "model": model,
        "state": best_state,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss,
        "history": pd.DataFrame(history),
        "selected_epoch_metrics": history[best_epoch - 1],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare lightweight Amrita SLR isolated-sign models."
    )
    parser.parse_args()
    set_seed()
    sequence_path = DATA_DIR / "X_sequences.npy"
    metadata_path = DATA_DIR / "metadata.csv"
    if not sequence_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "Amrita sequences are missing. Run "
            "preprocessing/prepare_amrita_sequences.py first."
        )

    sequences = np.load(sequence_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path)
    if metadata["Normalized_Label"].isna().any():
        raise ValueError("Amrita sequence metadata contains missing class labels.")
    labels = metadata["Normalized_Label"].astype(str).to_numpy()
    if sequences.shape != (len(metadata), 32, 261):
        raise ValueError(
            f"Expected ({len(metadata)}, 32, 261), got {sequences.shape}."
        )
    if not np.isfinite(sequences).all():
        raise ValueError("Amrita sequences contain NaN or infinity.")

    classes = sorted(set(labels.tolist()))
    label_to_id = {label: index for index, label in enumerate(classes)}
    encoded = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    train_indices, validation_indices, test_indices = class_stratified_split(labels)
    if (
        set(train_indices) & set(validation_indices)
        or set(train_indices) & set(test_indices)
        or set(validation_indices) & set(test_indices)
    ):
        raise RuntimeError("Data split overlap detected.")

    split_labels = np.empty(len(metadata), dtype=object)
    split_labels[train_indices] = "TRAIN"
    split_labels[validation_indices] = "VALIDATION"
    split_labels[test_indices] = "TEST"
    metadata["Split"] = split_labels
    metadata["Signer_Independent"] = False

    X = np.asarray(sequences, dtype=np.float32)
    split_arrays = (
        X[train_indices],
        X[validation_indices],
        X[test_indices],
        encoded[train_indices],
        encoded[validation_indices],
        encoded[test_indices],
    )
    counts = np.bincount(split_arrays[3], minlength=len(classes))
    weights = torch.tensor(
        np.sqrt(counts.sum() / np.maximum(counts, 1)),
        dtype=torch.float32,
    )
    weights = weights / weights.mean()

    candidates = [
        train_candidate("GRU", split_arrays, weights, classes),
        train_candidate(
            "Temporal statistics", split_arrays, weights, classes
        ),
    ]
    selected = max(
        candidates,
        key=lambda item: (
            item["best_validation_accuracy"],
            -item["best_validation_loss"],
        ),
    )

    selected_model = selected["model"].to(DEVICE)
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(split_arrays[2]),
            torch.from_numpy(split_arrays[5]),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE))
    test_loss, test_accuracy = run_epoch(selected_model, test_loader, criterion)

    start = __import__("time").perf_counter()
    selected_model.eval()
    with torch.inference_mode():
        for features, _ in test_loader:
            selected_model(features.to(DEVICE))
    inference_seconds_per_video = (
        __import__("time").perf_counter() - start
    ) / len(test_indices)

    all_predictions, all_targets = [], []
    with torch.inference_mode():
        for features, labels_batch in test_loader:
            logits = selected_model(features.to(DEVICE))
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(labels_batch.tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets,
        all_predictions,
        labels=list(range(len(classes))),
        average="macro",
        zero_division=0,
    )
    majority_id = int(np.bincount(split_arrays[3]).argmax())
    majority_baseline = accuracy_score(
        all_targets, np.full(len(all_targets), majority_id)
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULT_ROOT / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODEL_DIR / f"amrita_isolated_{stamp}.pth"
    metadata.to_csv(run_dir / "split_metadata.csv", index=False)
    for candidate in candidates:
        candidate["history"].to_csv(
            run_dir / f"{candidate['name'].lower().replace(' ', '_')}_history.csv",
            index=False,
        )
    pd.DataFrame(
        [
            {
                "architecture": candidate["name"],
                "best_epoch": candidate["best_epoch"],
                "best_validation_accuracy": candidate["best_validation_accuracy"],
                "best_validation_loss": candidate["best_validation_loss"],
                "selected": candidate is selected,
            }
            for candidate in candidates
        ]
    ).to_csv(run_dir / "validation_model_comparison.csv", index=False)
    pd.DataFrame(
        {"class_id": range(len(classes)), "label": classes}
    ).to_csv(run_dir / "class_mapping.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for candidate in candidates:
        history = candidate["history"]
        axes[0].plot(
            history["epoch"],
            history["train_loss"],
            label=f"{candidate['name']} train",
            alpha=0.8,
        )
        axes[0].plot(
            history["epoch"],
            history["validation_loss"],
            linestyle="--",
            label=f"{candidate['name']} validation",
            alpha=0.8,
        )
        axes[1].plot(
            history["epoch"],
            history["train_accuracy"],
            label=f"{candidate['name']} train",
            alpha=0.8,
        )
        axes[1].plot(
            history["epoch"],
            history["validation_accuracy"],
            linestyle="--",
            label=f"{candidate['name']} validation",
            alpha=0.8,
        )
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(figure)

    report = classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(run_dir / "test_classification_report.csv")
    pd.DataFrame(
        (test_confusion := confusion_matrix(
            all_targets, all_predictions, labels=list(range(len(classes)))
        )),
        index=classes,
        columns=classes,
    ).to_csv(run_dir / "test_confusion_matrix.csv")
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(test_confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    tick_step = max(1, len(classes) // 20)
    ticks = list(range(0, len(classes), tick_step))
    axis.set_xticks(ticks, [classes[index] for index in ticks], rotation=80, ha="right", fontsize=7)
    axis.set_yticks(ticks, [classes[index] for index in ticks], fontsize=7)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Amrita SLR · held-out test confusion matrix")
    figure.tight_layout()
    figure.savefig(run_dir / "test_confusion_matrix.png", dpi=150)
    plt.close(figure)

    metrics = {
        "dataset": "Amrita SLR",
        "task": "isolated sign classification",
        "model": selected["name"],
        "best_epoch": selected["best_epoch"],
        "training_accuracy_at_selected_epoch": selected[
            "selected_epoch_metrics"
        ]["train_accuracy"],
        "validation_accuracy": selected["best_validation_accuracy"],
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "test_macro_precision": float(precision),
        "test_macro_recall": float(recall),
        "test_macro_f1": float(f1),
        "majority_class_test_baseline": float(majority_baseline),
        "model_forward_seconds_per_video": inference_seconds_per_video,
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "class_count": len(classes),
        "signer_independent": False,
        "split_method": "seeded class-stratified video-level split",
        "confidence_calibrated": False,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "dataset": "Amrita SLR",
            "task": "isolated sign classification",
            "architecture": selected["name"],
            "model_state_dict": selected["state"],
            "input_size": 261,
            "hidden_size": 64 if selected["name"] == "GRU" else 128,
            "num_classes": len(classes),
            "dropout": 0.35 if selected["name"] == "GRU" else 0.4,
            "classes": classes,
            "validation_accuracy": selected["best_validation_accuracy"],
            "signer_independent": False,
        },
        checkpoint_path,
    )
    pointer_path = MODEL_DIR / "amrita_isolated_latest.json"
    pointer_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                "results": str(run_dir.relative_to(PROJECT_ROOT)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Selected architecture:", selected["name"])
    print("Validation accuracy:", selected["best_validation_accuracy"])
    print("Test accuracy:", test_accuracy)
    print("Macro precision/recall/F1:", precision, recall, f1)
    print("Majority-class baseline:", majority_baseline)
    print("Checkpoint:", checkpoint_path)
    print("Results:", run_dir)


if __name__ == "__main__":
    main()
