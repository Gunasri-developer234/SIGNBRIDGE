
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    PROJECT_ROOT / "datasets" / "annotations"
    / "amrita_annotations.csv"
)

MAPPING_FILE = (
    PROJECT_ROOT / "datasets" / "annotations"
    / "amrita_class_mapping.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

INVALID_REPORT = OUTPUT_PATH / "amrita_invalid_annotations.csv"

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def main():

    print("\nAMRITA SLR ANNOTATION VALIDATION")
    print("=" * 60)

    if not ANNOTATION_FILE.exists():
        print("Annotation CSV not found.")
        return

    if not MAPPING_FILE.exists():
        print("Class mapping CSV not found.")
        return

    annotations = pd.read_csv(ANNOTATION_FILE)
    mapping = pd.read_csv(MAPPING_FILE)

    print(f"\nAnnotation records: {len(annotations)}")
    print(f"Class mapping records: {len(mapping)}")

    invalid_records = []

    # Check required columns
    required_columns = [
        "Video_Path",
        "Class_ID",
        "Original_Label",
        "Normalized_Label"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in annotations.columns
    ]

    if missing_columns:
        print(f"Missing columns: {missing_columns}")
        return

    # Check file existence and category consistency
    for _, row in annotations.iterrows():

        video_path = PROJECT_ROOT / row["Video_Path"]

        problems = []

        if not video_path.is_file():
            problems.append("FILE_NOT_FOUND")
        else:
            actual_category = video_path.parent.name

            if actual_category != row["Original_Label"]:
                problems.append("CATEGORY_PATH_MISMATCH")

        if pd.isna(row["Class_ID"]):
            problems.append("MISSING_CLASS_ID")

        if pd.isna(row["Normalized_Label"]):
            problems.append("MISSING_LABEL")

        if problems:
            invalid_records.append({
                "Video_Path": row["Video_Path"],
                "Problems": ";".join(problems)
            })

    invalid_df = pd.DataFrame(
        invalid_records,
        columns=["Video_Path", "Problems"]
    )

    invalid_df.to_csv(INVALID_REPORT, index=False)

    # Check duplicate paths
    duplicate_paths = annotations["Video_Path"].duplicated().sum()

    # Check class mapping consistency
    mapping_errors = []

    mapping_lookup = mapping.set_index("Class_ID")[
        "Normalized_Label"
    ].to_dict()

    for _, row in annotations.iterrows():

        expected_label = mapping_lookup.get(row["Class_ID"])

        if expected_label != row["Normalized_Label"]:
            mapping_errors.append(row["Video_Path"])

    # Check category counts
    annotation_classes = set(annotations["Class_ID"])
    mapping_classes = set(mapping["Class_ID"])

    missing_mapping_classes = annotation_classes - mapping_classes
    unused_mapping_classes = mapping_classes - annotation_classes

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    print(f"Total annotation records: {len(annotations)}")
    print(f"Valid file/category records: {len(annotations) - len(invalid_df)}")
    print(f"Invalid records: {len(invalid_df)}")
    print(f"Duplicate video paths: {duplicate_paths}")
    print(f"Class mapping errors: {len(mapping_errors)}")
    print(f"Missing class mappings: {len(missing_mapping_classes)}")
    print(f"Unused class mappings: {len(unused_mapping_classes)}")

    print("\nVIDEO COUNTS PER CLASS")
    print(
        annotations.groupby(
            ["Class_ID", "Normalized_Label"]
        ).size().to_string()
    )

    print("\n" + "=" * 60)

    if (
        len(invalid_df) == 0
        and duplicate_paths == 0
        and len(mapping_errors) == 0
        and len(missing_mapping_classes) == 0
    ):
        print("ANNOTATION VALIDATION PASSED")
    else:
        print("ANNOTATION VALIDATION NEEDS INVESTIGATION")

    print(f"\nInvalid-record report: {INVALID_REPORT}")


if __name__ == "__main__":
    main()
