import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_FILE = (
    PROJECT_ROOT
    / "datasets/processed/isl_cslrt_sequences/isl_sequences.npy"
)

SEQUENCE_METADATA_FILE = (
    PROJECT_ROOT
    / "datasets/processed/isl_cslrt_sequences/isl_sequence_metadata.csv"
)

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "results/dataset_audit/isl_cslrt_frame_extraction_report.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "datasets/processed/isl_training_data"
)

REPORT_DIR = (
    PROJECT_ROOT / "results/dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_VIDEOS = 492


def main():

    print("\nSIGNBRIDGE - TRAINING DATASET PREPARATION")
    print("=" * 55)

    # --------------------------------------------------
    # STEP 1: LOAD FILES
    # --------------------------------------------------

    print("\nSTEP 1: Loading files...")

    for file in [
        SEQUENCE_FILE,
        SEQUENCE_METADATA_FILE,
        ANNOTATION_FILE
    ]:
        if not file.exists():
            raise FileNotFoundError(f"File not found: {file}")

    sequences = np.load(SEQUENCE_FILE)

    sequence_metadata = pd.read_csv(
        SEQUENCE_METADATA_FILE
    )

    annotations = pd.read_csv(
        ANNOTATION_FILE
    )

    print("Sequence shape:", sequences.shape)
    print("Sequence metadata:", len(sequence_metadata))
    print("Annotation records:", len(annotations))

    # --------------------------------------------------
    # STEP 2: VALIDATE INPUTS
    # --------------------------------------------------

    print("\nSTEP 2: Validating input files...")

    required_metadata = [
        "Video_ID",
        "Sentence_Folder",
        "Sequence_Status"
    ]

    required_annotations = [
        "Video_ID",
        "Video_Path",
        "Filename",
        "Sentence_Folder",
        "English_Sentence",
        "ISL_Gloss",
        "Extraction_Status"
    ]

    for column in required_metadata:
        if column not in sequence_metadata.columns:
            raise ValueError(
                f"Missing sequence metadata column: {column}"
            )

    for column in required_annotations:
        if column not in annotations.columns:
            raise ValueError(
                f"Missing annotation column: {column}"
            )

    if sequences.ndim != 3:
        raise ValueError("Sequence array must have 3 dimensions.")

    if len(sequences) != len(sequence_metadata):
        raise ValueError(
            "Sequence count and metadata count do not match."
        )

    if sequence_metadata["Video_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Video_ID found in sequence metadata."
        )

    if annotations["Video_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Video_ID found in annotation report."
        )

    if not np.isfinite(sequences).all():
        raise ValueError(
            "Sequence array contains non-finite values."
        )

    # --------------------------------------------------
    # STEP 3: JOIN USING VIDEO_ID
    # --------------------------------------------------

    print("\nSTEP 3: Matching sequences and annotations...")

    metadata = sequence_metadata.merge(
        annotations,
        on="Video_ID",
        how="left",
        suffixes=("_sequence", "_annotation"),
        validate="one_to_one",
        indicator=True
    )

    matched_count = (
        metadata["_merge"] == "both"
    ).sum()

    print("Matched records:", matched_count)

    if matched_count != len(sequence_metadata):
        raise ValueError(
            "Some sequences could not be matched to annotations."
        )

    metadata.drop(columns=["_merge"], inplace=True)

    # --------------------------------------------------
    # STEP 4: CHECK FOLDER CONSISTENCY
    # --------------------------------------------------

    print("\nSTEP 4: Checking sentence folder consistency...")

    folder_match = (
        metadata["Sentence_Folder_sequence"]
        == metadata["Sentence_Folder_annotation"]
    )

    print("Matching folders:", folder_match.sum())
    print("Mismatching folders:", (~folder_match).sum())

    if not folder_match.all():
        raise ValueError(
            "Sentence folder mismatch detected."
        )

    # --------------------------------------------------
    # STEP 5: FILTER VALID SUPERVISED RECORDS
    # --------------------------------------------------

    print("\nSTEP 5: Selecting supervised records...")

    valid_mask = (
        metadata["Sequence_Status"].eq("SUCCESS")
        & metadata["Extraction_Status"].eq("SUCCESS")
        & metadata["English_Sentence"].notna()
        & metadata["ISL_Gloss"].notna()
        & metadata["English_Sentence"].astype(str).str.strip().ne("")
        & metadata["ISL_Gloss"].astype(str).str.strip().ne("")
    )

    valid_metadata = (
        metadata.loc[valid_mask]
        .copy()
        .reset_index(drop=True)
    )

    print("Valid supervised records:", len(valid_metadata))
    print("Excluded records:", len(metadata) - len(valid_metadata))

    if len(valid_metadata) == 0:
        raise RuntimeError("No valid supervised records found.")

    # --------------------------------------------------
    # STEP 6: ALIGN SEQUENCES
    # --------------------------------------------------

    print("\nSTEP 6: Aligning sequence array...")

    video_to_index = {
        video_id: index
        for index, video_id in enumerate(
            sequence_metadata["Video_ID"]
        )
    }

    selected_indices = [
        video_to_index[video_id]
        for video_id in valid_metadata["Video_ID"]
    ]

    X = sequences[selected_indices].astype(np.float32)

    # --------------------------------------------------
    # STEP 7: PREPARE LABELS
    # --------------------------------------------------

    print("\nSTEP 7: Preparing labels...")

    english_labels = (
        valid_metadata["English_Sentence"]
        .astype(str)
        .str.strip()
        .to_numpy()
    )

    gloss_labels = (
        valid_metadata["ISL_Gloss"]
        .astype(str)
        .str.strip()
        .to_numpy()
    )

    valid_metadata["Signer_ID"] = "NOT_VERIFIED"

    # --------------------------------------------------
    # STEP 8: SAVE DATASET
    # --------------------------------------------------

    print("\nSTEP 8: Saving training dataset...")

    np.save(
        OUTPUT_DIR / "X_sequences.npy",
        X
    )

    np.save(
        OUTPUT_DIR / "y_english.npy",
        english_labels
    )

    np.save(
        OUTPUT_DIR / "y_gloss.npy",
        gloss_labels
    )

    valid_metadata.to_csv(
        OUTPUT_DIR / "training_metadata.csv",
        index=False
    )

    # --------------------------------------------------
    # STEP 9: CREATE CLASS MAPPINGS
    # --------------------------------------------------

    english_classes = sorted(
        set(english_labels)
    )

    gloss_classes = sorted(
        set(gloss_labels)
    )

    english_mapping = pd.DataFrame({
        "Class_ID": range(len(english_classes)),
        "English_Sentence": english_classes
    })

    gloss_mapping = pd.DataFrame({
        "Class_ID": range(len(gloss_classes)),
        "ISL_Gloss": gloss_classes
    })

    english_mapping.to_csv(
        OUTPUT_DIR / "english_class_mapping.csv",
        index=False
    )

    gloss_mapping.to_csv(
        OUTPUT_DIR / "gloss_class_mapping.csv",
        index=False
    )

    # --------------------------------------------------
    # STEP 10: SUMMARY REPORT
    # --------------------------------------------------

    print("\nSTEP 10: Generating quality report...")

    summary = pd.DataFrame([{
        "Total_Input_Sequences": len(sequences),
        "Matched_Sequences": matched_count,
        "Supervised_Sequences": len(X),
        "Excluded_Sequences": len(metadata) - len(X),
        "Sequence_Shape": str(X.shape),
        "English_Classes": len(english_classes),
        "Gloss_Classes": len(gloss_classes),
        "Unique_Videos": valid_metadata["Video_ID"].nunique(),
        "Signer_ID_Status": "NOT_VERIFIED",
        "Finite_Value_Check": bool(np.isfinite(X).all()),
        "Overall_Status": (
            "PASSED"
            if (
                len(X) == EXPECTED_VIDEOS
                and len(X) == valid_metadata["Video_ID"].nunique()
                and np.isfinite(X).all()
            )
            else "REVIEW REQUIRED"
        )
    }])

    summary.to_csv(
        REPORT_DIR / "isl_training_dataset_summary.csv",
        index=False
    )

    print("\nTRAINING DATASET SUMMARY")
    print("-" * 45)

    print("Input sequences:", len(sequences))
    print("Matched sequences:", matched_count)
    print("Supervised sequences:", len(X))
    print("English classes:", len(english_classes))
    print("Gloss classes:", len(gloss_classes))
    print("Final sequence shape:", X.shape)
    print("Signer IDs: NOT VERIFIED")

    print("\nSaved files:")
    print(OUTPUT_DIR)

    print("\nOVERALL STATUS:", summary.iloc[0]["Overall_Status"])

    print("\nSIGNBRIDGE TRAINING DATASET PREPARATION FINISHED.")


if __name__ == "__main__":
    main()