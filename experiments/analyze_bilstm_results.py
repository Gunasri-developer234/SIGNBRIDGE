import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results" / "bilstm"
DATA_DIR = ROOT / "datasets" / "processed" / "isl_data_splits"

history_file = RESULT_DIR / "training_history.csv"
report_file = RESULT_DIR / "classification_report.csv"
confusion_file = RESULT_DIR / "confusion_matrix.csv"

print("\n" + "=" * 60)
print("SIGNBRIDGE - BILSTM PERFORMANCE DIAGNOSTICS")
print("=" * 60)

# --------------------------------------------------
# 1. TRAINING HISTORY
# --------------------------------------------------

history = pd.read_csv(history_file)

best_epoch = history["Validation_Loss"].idxmin()
best_row = history.loc[best_epoch]

print("\n1. BEST VALIDATION PERFORMANCE")
print("Best epoch:", int(best_row["Epoch"]))
print("Training accuracy:", round(best_row["Train_Accuracy"], 4))
print("Validation accuracy:", round(best_row["Validation_Accuracy"], 4))
print("Training loss:", round(best_row["Train_Loss"], 4))
print("Validation loss:", round(best_row["Validation_Loss"], 4))

print("\nLast training epoch:")
print(history.tail(1).to_string(index=False))

# --------------------------------------------------
# 2. CLASSIFICATION REPORT
# --------------------------------------------------

report = pd.read_csv(report_file, index_col=0)

class_rows = report[
    ~report.index.isin(["accuracy", "macro avg", "weighted avg"])
]

class_rows = class_rows[
    pd.to_numeric(class_rows["support"], errors="coerce").notna()
]

print("\n2. CLASS-WISE TEST PERFORMANCE")

print("Evaluated classes:", len(class_rows))

print("Classes with zero recall:",
      (class_rows["recall"] == 0).sum())

print("Classes with non-zero recall:",
      (class_rows["recall"] > 0).sum())

print("\nTop 10 classes by F1-score:")

print(
    class_rows.sort_values(
        "f1-score", ascending=False
    ).head(10).to_string()
)

# --------------------------------------------------
# 3. CONFUSION MATRIX
# --------------------------------------------------

matrix = pd.read_csv(confusion_file, index_col=0)

matrix_values = matrix.to_numpy()

print("\n3. CONFUSION MATRIX ANALYSIS")

print("Matrix shape:", matrix_values.shape)

correct_predictions = np.trace(matrix_values)
total_predictions = matrix_values.sum()

print("Correct predictions:", correct_predictions)
print("Total predictions:", total_predictions)

print(
    "Calculated accuracy:",
    round(correct_predictions / total_predictions, 4)
)

# --------------------------------------------------
# 4. PREDICTION DISTRIBUTION
# --------------------------------------------------

predicted_counts = matrix.sum(axis=0).sort_values(ascending=False)

print("\n4. MOST FREQUENTLY PREDICTED CLASSES")

print(predicted_counts.head(10).to_string())

# --------------------------------------------------
# 5. SAVE DIAGNOSTIC REPORT
# --------------------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Best Epoch",
        "Best Training Accuracy",
        "Best Validation Accuracy",
        "Best Training Loss",
        "Best Validation Loss",
        "Test Correct Predictions",
        "Test Total Predictions",
        "Test Accuracy",
        "Classes with Zero Recall",
        "Classes with Non-Zero Recall"
    ],
    "Value": [
        int(best_row["Epoch"]),
        best_row["Train_Accuracy"],
        best_row["Validation_Accuracy"],
        best_row["Train_Loss"],
        best_row["Validation_Loss"],
        correct_predictions,
        total_predictions,
        correct_predictions / total_predictions,
        (class_rows["recall"] == 0).sum(),
        (class_rows["recall"] > 0).sum()
    ]
})

output_file = RESULT_DIR / "bilstm_diagnostic_summary.csv"

summary.to_csv(output_file, index=False)

print("\nDiagnostic report saved:")
print(output_file)

print("\n" + "=" * 60)
print("DIAGNOSTICS COMPLETED")
print("=" * 60)