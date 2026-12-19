
"""
SIGNBRIDGE
Feature Ablation Experiment

Experiments:
A. Pose only                  - 132 features
B. Pose + hand landmarks      - 252 features
C. Pose + hands + indicators  - 255 features

Dataset:
ISL-CSLRT processed sequences

Target:
English sentence classification

Important:
This experiment uses the existing class-aware splits.
It is NOT signer-independent because signer IDs are unverified.
"""

import json
import random
import copy
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "datasets" / "processed" / "isl_data_splits"

RESULT_DIR = PROJECT_ROOT / "results" / "feature_ablation"

MODEL_DIR = PROJECT_ROOT / "models" / "saved_models" / "feature_ablation"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3

LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 12

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_array(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    # Object arrays are required for sentence-string labels.
    return np.load(path, allow_pickle=True)


def load_dataset():

    print("\nSTEP 1: Loading dataset splits...")

    X_train = load_array("X_train.npy")
    X_val = load_array("X_validation.npy")
    X_test = load_array("X_test.npy")

    y_train = load_array("y_english_train.npy")
    y_val = load_array("y_english_validation.npy")
    y_test = load_array("y_english_test.npy")

    # Feature arrays must be numerical.
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    # Convert sentence labels to strings.
    y_train = np.asarray(
        [str(x).strip() for x in y_train],
        dtype=str
    )

    y_val = np.asarray(
        [str(x).strip() for x in y_val],
        dtype=str
    )

    y_test = np.asarray(
        [str(x).strip() for x in y_test],
        dtype=str
    )

    # Validate dimensions.
    if X_train.ndim != 3:
        raise ValueError("Training features must be 3D.")

    if X_val.ndim != 3 or X_test.ndim != 3:
        raise ValueError("Validation and test features must be 3D.")

    if X_train.shape[1:] != (32, 261):
        raise ValueError(
            f"Unexpected training shape: {X_train.shape}"
        )

    if X_val.shape[1:] != (32, 261):
        raise ValueError(
            f"Unexpected validation shape: {X_val.shape}"
        )

    if X_test.shape[1:] != (32, 261):
        raise ValueError(
            f"Unexpected test shape: {X_test.shape}"
        )

    if not (
        len(X_train) == len(y_train)
        and len(X_val) == len(y_val)
        and len(X_test) == len(y_test)
    ):
        raise ValueError("Feature and label counts do not match.")

    if not (
        np.isfinite(X_train).all()
        and np.isfinite(X_val).all()
        and np.isfinite(X_test).all()
    ):
        raise ValueError("Feature arrays contain NaN or infinity.")

    print("Training samples  :", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples      :", len(X_test))

    print("Original feature shape:", X_train.shape)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# ============================================================
# 4. ENGLISH LABEL ENCODING
# ============================================================

def encode_labels(y_train, y_val, y_test):

    print("\nSTEP 2: Encoding English sentence labels...")

    # Build mapping ONLY from training labels.
    classes = sorted(set(y_train.tolist()))

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    id_to_label = {
        index: label
        for label, index in label_to_id.items()
    }

    def convert(labels, split_name):

        unknown = sorted(
            set(labels.tolist()) - set(label_to_id.keys())
        )

        if unknown:
            raise ValueError(
                f"{len(unknown)} unseen classes in {split_name}. "
                f"Examples: {unknown[:5]}"
            )

        return np.asarray(
            [label_to_id[label] for label in labels],
            dtype=np.int64
        )

    y_train_encoded = convert(y_train, "training set")
    y_val_encoded = convert(y_val, "validation set")
    y_test_encoded = convert(y_test, "test set")

    # Save mapping.
    mapping_path = MODEL_DIR / "english_label_mapping.json"

    with open(mapping_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                str(index): label
                for index, label in id_to_label.items()
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Number of English classes:", len(classes))
    print("Label mapping saved:", mapping_path)

    return (
        y_train_encoded,
        y_val_encoded,
        y_test_encoded,
        id_to_label,
        len(classes)
    )


# ============================================================
# 5. FEATURE SELECTION
# ============================================================

def select_features(X, experiment):

    """
    Original feature layout:

    Pose:
        0:132

    Left hand:
        132:195
        Wrist: 132:135
        Remaining hand: 135:195

    Right hand:
        195:258
        Wrist: 195:198
        Remaining hand: 198:258

    Detection indicators:
        258:261

    Wrist coordinates are excluded from hand features because
    they are constant zero under wrist-relative normalization.
    """

    pose = X[:, :, 0:132]

    left_hand = X[:, :, 135:195]
    right_hand = X[:, :, 198:258]

    detection_flags = X[:, :, 258:261]

    if experiment == "A":

        # Pose only: 132 features.
        selected = pose

    elif experiment == "B":

        # Pose + hand landmarks: 252 features.
        selected = np.concatenate(
            [pose, left_hand, right_hand],
            axis=2
        )

    elif experiment == "C":

        # Pose + hand landmarks + detection indicators: 255.
        selected = np.concatenate(
            [
                pose,
                left_hand,
                right_hand,
                detection_flags
            ],
            axis=2
        )

    else:

        raise ValueError("Unknown experiment.")

    return np.ascontiguousarray(
        selected,
        dtype=np.float32
    )


# ============================================================
# 6. PYTORCH DATASET
# ============================================================

class SignDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


# ============================================================
# 7. BiLSTM MODEL
# ============================================================

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        num_classes,
        dropout
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        # Last forward and backward hidden states.
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            [forward_hidden, backward_hidden],
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == y_batch
        ).sum().item()

        total += y_batch.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ============================================================
# 9. VALIDATION FUNCTION
# ============================================================

def evaluate_loss(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * X_batch.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == y_batch
            ).sum().item()

            total += y_batch.size(0)

    return (
        total_loss / total,
        correct / total
    )


# ============================================================
# 10. PREDICTION FUNCTION
# ============================================================

def predict(model, loader):

    model.eval()

    all_predictions = []
    all_actual = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)

            outputs = model(X_batch)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_actual.extend(
                y_batch.numpy()
            )

    return (
        np.asarray(all_actual, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64)
    )


# ============================================================
# 11. RUN ONE ABLATION EXPERIMENT
# ============================================================

def run_experiment(
    experiment_name,
    description,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    num_classes,
    id_to_label
):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT {experiment_name}: {description}")
    print("=" * 65)

    set_seed(SEED)

    # Select features.
    train_features = select_features(
        X_train,
        experiment_name
    )

    val_features = select_features(
        X_val,
        experiment_name
    )

    test_features = select_features(
        X_test,
        experiment_name
    )

    input_size = train_features.shape[2]

    print("Input feature dimension:", input_size)

    # Build datasets.
    train_dataset = SignDataset(
        train_features,
        y_train
    )

    val_dataset = SignDataset(
        val_features,
        y_val
    )

    test_dataset = SignDataset(
        test_features,
        y_test
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # Build model.
    model = BiLSTMClassifier(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=num_classes,
        dropout=DROPOUT
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", parameter_count)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    print("\nStarting training...\n")

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = evaluate_loss(
            model,
            val_loader,
            criterion
        )

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,
            "train_accuracy": train_accuracy,

            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy

        })

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # Restore best model.
    if best_state is None:

        raise RuntimeError(
            f"No valid model checkpoint for experiment {experiment_name}"
        )

    model.load_state_dict(best_state)

    # Save model.
    model_path = (
        MODEL_DIR /
        f"bilstm_experiment_{experiment_name}.pth"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": input_size,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "num_classes": num_classes,
            "best_epoch": best_epoch,
            "experiment": experiment_name,
            "seed": SEED
        },
        model_path
    )

    # Save training history.
    history_df = pd.DataFrame(history)

    history_path = (
        RESULT_DIR /
        f"experiment_{experiment_name}_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # Evaluate on test set.
    actual, predicted = predict(
        model,
        test_loader
    )

    test_accuracy = accuracy_score(
        actual,
        predicted
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )
    )

    # Classification report.
    class_ids = list(range(num_classes))

    target_names = [
        id_to_label[index]
        for index in class_ids
    ]

    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = (
        RESULT_DIR /
        f"experiment_{experiment_name}_classification_report.csv"
    )

    report_df.to_csv(report_path)

    # Confusion matrix.
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=class_ids
    )

    matrix_path = (
        RESULT_DIR /
        f"experiment_{experiment_name}_confusion_matrix.csv"
    )

    pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names
    ).to_csv(matrix_path)

    # Save predictions.
    prediction_df = pd.DataFrame({

        "actual_id": actual,
        "predicted_id": predicted,

        "actual_sentence": [
            id_to_label[int(x)]
            for x in actual
        ],

        "predicted_sentence": [
            id_to_label[int(x)]
            for x in predicted
        ],

        "correct": actual == predicted

    })

    prediction_path = (
        RESULT_DIR /
        f"experiment_{experiment_name}_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print("\nExperiment results")
    print("-" * 45)

    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")

    return {

        "experiment": experiment_name,
        "description": description,

        "input_features": input_size,
        "trainable_parameters": parameter_count,

        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,

        "test_accuracy": test_accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,

        "signer_independent": False

    }


# ============================================================
# 12. MAIN FUNCTION
# ============================================================

def main():

    set_seed(SEED)

    print("\nSIGNBRIDGE FEATURE ABLATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Random seed:", SEED)
    print("Signer-independent evaluation: NO")

    # Load features and sentence labels.
    (
        X_train,
        X_val,
        X_test,
        y_train_raw,
        y_val_raw,
        y_test_raw
    ) = load_dataset()

    # Encode labels.
    (
        y_train,
        y_val,
        y_test,
        id_to_label,
        num_classes
    ) = encode_labels(
        y_train_raw,
        y_val_raw,
        y_test_raw
    )

    print("\nNumber of output classes:", num_classes)

    # Define experiments.
    experiments = [

        (
            "A",
            "Pose only"
        ),

        (
            "B",
            "Pose + hand landmarks"
        ),

        (
            "C",
            "Pose + hands + detection indicators"
        )

    ]

    results = []

    for experiment_name, description in experiments:

        result = run_experiment(

            experiment_name=experiment_name,
            description=description,

            X_train=X_train,
            X_val=X_val,
            X_test=X_test,

            y_train=y_train,
            y_val=y_val,
            y_test=y_test,

            num_classes=num_classes,
            id_to_label=id_to_label

        )

        results.append(result)

    # Save comparison.
    summary_df = pd.DataFrame(results)

    summary_path = (
        RESULT_DIR /
        "feature_ablation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # Save configuration.
    configuration = {

        "project": "SIGNBRIDGE",

        "experiment": "Feature Ablation",

        "dataset": "ISL-CSLRT",

        "input_shape_original": [32, 261],

        "feature_configurations": {

            "A": "Pose only: 132 features",

            "B": "Pose + hands: 252 features",

            "C": "Pose + hands + detection indicators: 255 features"

        },

        "model": "Bidirectional LSTM",

        "hidden_size": HIDDEN_SIZE,

        "layers": NUM_LAYERS,

        "dropout": DROPOUT,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "max_epochs": MAX_EPOCHS,

        "early_stopping_patience": PATIENCE,

        "random_seed": SEED,

        "number_of_classes": num_classes,

        "signer_independent_evaluation": False

    }

    config_path = (
        RESULT_DIR /
        "feature_ablation_configuration.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("FEATURE ABLATION COMPLETED")
    print("=" * 65)

    print("\nFINAL COMPARISON")

    print(
        summary_df[
            [
                "experiment",
                "description",
                "input_features",
                "test_accuracy",
                "macro_f1"
            ]
        ].to_string(index=False)
    )

    print("\nSaved summary:")
    print(summary_path)

    print("\nResults directory:")
    print(RESULT_DIR)

    print("\nModel directory:")
    print(MODEL_DIR)

    print(
        "\nResearch note: These results use the existing "
        "class-aware split and are not signer-independent."
    )


# ============================================================
# 13. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
