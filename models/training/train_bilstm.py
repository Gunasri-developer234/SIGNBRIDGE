import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "isl_data_splits"
OUTPUT_DIR = ROOT / "models" / "saved_models"
RESULT_DIR = ROOT / "results" / "bilstm"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

BATCH_SIZE = 16
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 0.001
EPOCHS = 100
PATIENCE = 12

DEVICE = torch.device("cpu")


# ==========================================================
# 2. REPRODUCIBILITY
# ==========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==========================================================
# 3. DATASET CLASS
# ==========================================================

class ISLDataset(Dataset):

    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(
            sequences, dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


# ==========================================================
# 4. BILSTM MODEL
# ==========================================================

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        num_classes,
        dropout
    ):

        super(BiLSTMClassifier, self).__init__()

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

        # Final forward and backward hidden states
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# ==========================================================
# 5. LOAD DATA
# ==========================================================

def load_data():

    print("\nSTEP 1: Loading prepared datasets...")

    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val = np.load(DATA_DIR / "X_validation.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")

    y_train = np.load(
        DATA_DIR / "y_english_train.npy",
        allow_pickle=True
    )

    y_val = np.load(
        DATA_DIR / "y_english_validation.npy",
        allow_pickle=True
    )

    y_test = np.load(
        DATA_DIR / "y_english_test.npy",
        allow_pickle=True
    )

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ==========================================================
# 6. ENCODE LABELS
# ==========================================================

def encode_labels(y_train, y_val, y_test):

    print("\nSTEP 2: Encoding sentence labels...")

    classes = sorted(set(y_train.astype(str)))

    class_to_index = {
        label: index
        for index, label in enumerate(classes)
    }

    def convert(labels):

        unknown = set(labels.astype(str)) - set(class_to_index)

        if unknown:
            raise ValueError(
                f"Unknown labels found: {unknown}"
            )

        return np.array(
            [class_to_index[label] for label in labels.astype(str)],
            dtype=np.int64
        )

    y_train_encoded = convert(y_train)
    y_val_encoded = convert(y_val)
    y_test_encoded = convert(y_test)

    mapping_path = OUTPUT_DIR / "english_label_mapping.json"

    with open(mapping_path, "w", encoding="utf-8") as file:
        json.dump(
            class_to_index,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Number of sentence classes:", len(classes))
    print("Label mapping saved:", mapping_path)

    return (
        y_train_encoded,
        y_val_encoded,
        y_test_encoded,
        classes
    )


# ==========================================================
# 7. TRAINING FUNCTION
# ==========================================================

def train_model(model, train_loader, val_loader):

    print("\nSTEP 3: Training BiLSTM model...")

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    history = []

    for epoch in range(EPOCHS):

        # ---------------- TRAINING ----------------

        model.train()

        train_loss = 0
        train_predictions = []
        train_targets = []

        for sequences, labels in train_loader:

            sequences = sequences.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(sequences)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            train_predictions.extend(
                predictions.detach().cpu().numpy()
            )

            train_targets.extend(
                labels.detach().cpu().numpy()
            )

        train_loss /= len(train_loader)

        train_accuracy = accuracy_score(
            train_targets,
            train_predictions
        )

        # ---------------- VALIDATION ----------------

        model.eval()

        val_loss = 0
        val_predictions = []
        val_targets = []

        with torch.no_grad():

            for sequences, labels in val_loader:

                sequences = sequences.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(sequences)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

                predictions = torch.argmax(outputs, dim=1)

                val_predictions.extend(
                    predictions.cpu().numpy()
                )

                val_targets.extend(
                    labels.cpu().numpy()
                )

        val_loss /= len(val_loader)

        val_accuracy = accuracy_score(
            val_targets,
            val_predictions
        )

        history.append({
            "Epoch": epoch + 1,
            "Train_Loss": train_loss,
            "Train_Accuracy": train_accuracy,
            "Validation_Loss": val_loss,
            "Validation_Accuracy": val_accuracy
        })

        print(
            f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        # ---------------- EARLY STOPPING ----------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    if best_model_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_model_state)

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULT_DIR / "training_history.csv",
        index=False
    )

    return model


# ==========================================================
# 8. TEST EVALUATION
# ==========================================================

def evaluate_model(model, test_loader, classes):

    print("\nSTEP 4: Evaluating on test data...")

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for sequences, labels in test_loader:

            sequences = sequences.to(DEVICE)

            outputs = model(sequences)

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual.extend(
                labels.numpy()
            )

    accuracy = accuracy_score(actual, predictions)

    report = classification_report(
        actual,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        RESULT_DIR / "classification_report.csv"
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=list(range(len(classes)))
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    ).to_csv(
        RESULT_DIR / "confusion_matrix.csv"
    )

    print("\nTest Accuracy:", round(accuracy, 4))

    print("\nClassification report saved.")
    print("Confusion matrix saved.")

    return accuracy


# ==========================================================
# 9. MAIN PROGRAM
# ==========================================================

def main():

    print("\n" + "=" * 65)
    print("SIGNBRIDGE - BIDIRECTIONAL ISL RESEARCH")
    print("BiLSTM BASELINE TRAINING")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    # Load datasets
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = load_data()

    # Encode labels
    (
        y_train_encoded,
        y_val_encoded,
        y_test_encoded,
        classes
    ) = encode_labels(
        y_train,
        y_val,
        y_test
    )

    # Create dataset objects
    train_dataset = ISLDataset(
        X_train,
        y_train_encoded
    )

    val_dataset = ISLDataset(
        X_val,
        y_val_encoded
    )

    test_dataset = ISLDataset(
        X_test,
        y_test_encoded
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Initialize model
    print("\nSTEP 2: Initializing BiLSTM...")

    model = BiLSTMClassifier(
        input_size=X_train.shape[2],
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=len(classes),
        dropout=DROPOUT
    ).to(DEVICE)

    print(model)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nTotal model parameters:", total_parameters)

    # Train model
    model = train_model(
        model,
        train_loader,
        val_loader
    )

    # Evaluate model
    test_accuracy = evaluate_model(
        model,
        test_loader,
        classes
    )

    # Save model
    model_path = OUTPUT_DIR / "signbridge_bilstm.pth"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[2],
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "num_classes": len(classes),
        "dropout": DROPOUT,
        "classes": classes,
        "test_accuracy": test_accuracy
    }, model_path)

    print("\nModel saved:", model_path)

    print("\n" + "=" * 65)
    print("BILSTM TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()