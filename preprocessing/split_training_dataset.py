import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "datasets" / "processed" / "isl_training_data"
OUTPUT_DIR = ROOT / "datasets" / "processed" / "isl_data_splits"
REPORT_DIR = ROOT / "results" / "dataset_audit"

X_FILE = DATA_DIR / "X_sequences.npy"
Y_ENGLISH_FILE = DATA_DIR / "y_english.npy"
Y_GLOSS_FILE = DATA_DIR / "y_gloss.npy"
META_FILE = DATA_DIR / "training_metadata.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# --------------------------------------------------
# CLASS-AWARE DATA SPLITTING
# --------------------------------------------------

def split_class_indices(labels):

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    validation_indices = []
    test_indices = []

    class_counts = pd.Series(labels).value_counts()

    for class_label in class_counts.index:

        indices = np.where(labels == class_label)[0]
        indices = rng.permutation(indices)

        count = len(indices)

        # Single-sample classes remain in training
        if count == 1:
            train_indices.extend(indices)
            continue

        # Allocate at least one sample to validation and test
        test_count = max(1, round(count * 0.15))
        validation_count = max(1, round(count * 0.15))

        train_count = count - test_count - validation_count

        if train_count < 1:
            raise ValueError(
                f"Not enough samples for class: {class_label}"
            )

        train_indices.extend(indices[:train_count])

        validation_indices.extend(
            indices[train_count:train_count + validation_count]
        )

        test_indices.extend(
            indices[train_count + validation_count:]
        )

    # Shuffle indices within each split
    train_indices = rng.permutation(train_indices)
    validation_indices = rng.permutation(validation_indices)
    test_indices = rng.permutation(test_indices)

    return train_indices, validation_indices, test_indices


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("SIGNBRIDGE - TRAINING DATA SPLIT")
    print("=" * 60)

    # Check input files
    required_files = [
        X_FILE,
        Y_ENGLISH_FILE,
        Y_GLOSS_FILE,
        META_FILE
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(f"Required file not found: {file}")

    print("\nSTEP 1: Loading training data...")

    X = np.load(X_FILE)
    y_english = np.load(Y_ENGLISH_FILE, allow_pickle=True)
    y_gloss = np.load(Y_GLOSS_FILE, allow_pickle=True)

    metadata = pd.read_csv(META_FILE)

    print("Sequence shape:", X.shape)
    print("English labels:", y_english.shape)
    print("Gloss labels:", y_gloss.shape)
    print("Metadata records:", len(metadata))

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    print("\nSTEP 2: Validating dataset...")

    if not (len(X) == len(y_english) == len(y_gloss) == len(metadata)):
        raise ValueError("Dataset files have different record counts.")

    if not np.isfinite(X).all():
        raise ValueError("Sequence data contains NaN or infinite values.")

    if "English_Sentence" not in metadata.columns:
        raise ValueError("English_Sentence column missing from metadata.")

    if "ISL_Gloss" not in metadata.columns:
        raise ValueError("ISL_Gloss column missing from metadata.")

    if metadata["English_Sentence"].isna().any():
        raise ValueError("Missing English sentence labels.")

    if metadata["ISL_Gloss"].isna().any():
        raise ValueError("Missing ISL gloss labels.")

    # Check label arrays against metadata
    if not np.array_equal(
        y_english.astype(str),
        metadata["English_Sentence"].astype(str).to_numpy()
    ):
        raise ValueError(
            "English label array does not match metadata row order."
        )

    if not np.array_equal(
        y_gloss.astype(str),
        metadata["ISL_Gloss"].astype(str).to_numpy()
    ):
        raise ValueError(
            "Gloss label array does not match metadata row order."
        )

    print("Dataset validation passed.")

    # --------------------------------------------------
    # SPLITTING
    # --------------------------------------------------

    print("\nSTEP 3: Creating class-aware splits...")

    train_idx, val_idx, test_idx = split_class_indices(y_english)

    # Ensure no overlap
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    # Ensure all samples are assigned
    all_indices = np.concatenate([train_idx, val_idx, test_idx])

    assert len(all_indices) == len(X)
    assert len(np.unique(all_indices)) == len(X)

    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Testing samples:", len(test_idx))

    # --------------------------------------------------
    # SAVE SPLIT DATA
    # --------------------------------------------------

    print("\nSTEP 4: Saving split datasets...")

    splits = {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx
    }

    for split_name, indices in splits.items():

        np.save(
            OUTPUT_DIR / f"X_{split_name}.npy",
            X[indices]
        )

        np.save(
            OUTPUT_DIR / f"y_english_{split_name}.npy",
            y_english[indices]
        )

        np.save(
            OUTPUT_DIR / f"y_gloss_{split_name}.npy",
            y_gloss[indices]
        )

    # --------------------------------------------------
    # SAVE METADATA WITH SPLIT NAMES
    # --------------------------------------------------

    metadata["Dataset_Split"] = ""

    metadata.loc[train_idx, "Dataset_Split"] = "TRAIN"
    metadata.loc[val_idx, "Dataset_Split"] = "VALIDATION"
    metadata.loc[test_idx, "Dataset_Split"] = "TEST"

    metadata.to_csv(
        OUTPUT_DIR / "split_metadata.csv",
        index=False
    )

    # --------------------------------------------------
    # SPLIT SUMMARY
    # --------------------------------------------------

    summary = []

    for split_name, indices in splits.items():

        summary.append({
            "Split": split_name.upper(),
            "Video_Count": len(indices),
            "Unique_English_Classes": len(
                np.unique(y_english[indices])
            ),
            "Unique_Gloss_Classes": len(
                np.unique(y_gloss[indices])
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        REPORT_DIR / "training_split_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # CLASS DISTRIBUTION REPORT
    # --------------------------------------------------

    class_report = metadata.groupby(
        ["English_Sentence", "Dataset_Split"]
    ).size().unstack(fill_value=0).reset_index()

    class_report.to_csv(
        REPORT_DIR / "training_split_class_distribution.csv",
        index=False
    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\nSTEP 5: Final verification...")

    print("\nSplit summary:")
    print(summary_df.to_string(index=False))

    print("\nTotal assigned samples:", len(all_indices))
    print("Original samples:", len(X))
    print("Overlapping samples: 0")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSplit summary saved:")
    print(REPORT_DIR / "training_split_summary.csv")

    print("\n" + "=" * 60)
    print("TRAINING DATA SPLIT COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()