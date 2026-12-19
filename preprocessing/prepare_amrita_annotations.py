import pandas as pd
from pathlib import Path
import re

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "sign project"

OUTPUT_PATH = PROJECT_ROOT / "datasets" / "annotations"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

ANNOTATION_FILE = OUTPUT_PATH / "amrita_annotations.csv"
CLASS_MAPPING_FILE = OUTPUT_PATH / "amrita_class_mapping.csv"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

# --------------------------------------------------
# LABEL NORMALIZATION
# --------------------------------------------------

# Preserve original folder names separately.
# Only apply these explicitly defined spelling/spacing changes.

LABEL_CORRECTIONS = {
    "tommorow": "tomorrow",
    "umberlla": "umbrella",
    "thankyou": "thank you",
    "goodmorning": "good morning",
    "youareperfect": "you are perfect"
}


def extract_category_number(folder_name):
    match = re.match(r"^(\d+)\.", folder_name)

    if match:
        return int(match.group(1))

    return None


def normalize_label(raw_label):
    label = re.sub(r"^\d+\.", "", raw_label).strip()

    corrected = LABEL_CORRECTIONS.get(
        label.lower(),
        label
    )

    return corrected.lower()


# --------------------------------------------------
# MAIN ANNOTATION PREPARATION
# --------------------------------------------------

def main():

    print("\nAMRITA SLR ANNOTATION PREPARATION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"Dataset folder not found: {DATASET_PATH}")
        return

    category_folders = [
        folder for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    ]

    category_folders.sort(
        key=lambda folder: (
            extract_category_number(folder.name) is None,
            extract_category_number(folder.name)
            if extract_category_number(folder.name) is not None
            else folder.name.lower()
        )
    )

    annotations = []
    class_mapping = []

    for class_id, category_folder in enumerate(
        category_folders
    ):

        raw_label = category_folder.name
        category_number = extract_category_number(raw_label)
        normalized_label = normalize_label(raw_label)

        class_mapping.append({
            "Class_ID": class_id,
            "Category_Number": category_number,
            "Original_Folder_Name": raw_label,
            "Normalized_Label": normalized_label
        })

        video_files = sorted([
            path for path in category_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        ])

        for video_path in video_files:

            annotations.append({
                "Video_Path": str(
                    video_path.relative_to(PROJECT_ROOT)
                ),
                "Filename": video_path.name,
                "Class_ID": class_id,
                "Original_Label": raw_label,
                "Normalized_Label": normalized_label,
                "Category_Number": category_number,
                "File_Extension": video_path.suffix.lower(),
                "File_Size_MB": round(
                    video_path.stat().st_size / (1024 * 1024),
                    3
                )
            })

        print(
            f"Processed: {raw_label} "
            f"({len(video_files)} videos)"
        )

    # --------------------------------------------------
    # SAVE ANNOTATIONS
    # --------------------------------------------------

    annotation_df = pd.DataFrame(annotations)
    mapping_df = pd.DataFrame(class_mapping)

    annotation_df.to_csv(
        ANNOTATION_FILE,
        index=False,
        encoding="utf-8"
    )

    mapping_df.to_csv(
        CLASS_MAPPING_FILE,
        index=False,
        encoding="utf-8"
    )

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ANNOTATION SUMMARY")
    print("-" * 60)

    print(f"Total categories: {len(mapping_df)}")
    print(f"Total video records: {len(annotation_df)}")
    print(
        f"Unique class IDs: "
        f"{annotation_df['Class_ID'].nunique()}"
    )
    print(
        f"Unique normalized labels: "
        f"{annotation_df['Normalized_Label'].nunique()}"
    )

    print("\nVIDEO COUNTS PER CLASS:")
    print(
        annotation_df.groupby(
            ["Class_ID", "Normalized_Label"]
        ).size().to_string()
    )

    print("\n" + "=" * 60)

    if annotation_df["Video_Path"].duplicated().any():
        print("WARNING: Duplicate video paths detected.")
    else:
        print("No duplicate video paths detected.")

    if annotation_df["Class_ID"].isna().any():
        print("WARNING: Missing class IDs detected.")
    else:
        print("All videos have class IDs.")

    print("\nANNOTATION FILES SAVED:")
    print(ANNOTATION_FILE)
    print(CLASS_MAPPING_FILE)

    print("\nANNOTATION PREPARATION COMPLETED")


if __name__ == "__main__":
    main()