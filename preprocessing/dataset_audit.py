import os
import csv
import cv2
from pathlib import Path
from collections import Counter

# =====================================================
# SIGNBRIDGE - DATASET AUDIT
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets" / "raw"

RESULTS_DIR = PROJECT_ROOT / "results" / "dataset_audit"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv",
    ".webm", ".mpeg", ".mpg"
}

ANNOTATION_EXTENSIONS = {
    ".csv", ".json", ".xml", ".txt",
    ".xlsx", ".xls", ".tsv"
}

METADATA_KEYWORDS = {
    "annotation", "metadata", "label",
    "gloss", "transcript", "split",
    "signer", "subject"
}


def get_file_size(path):
    return path.stat().st_size / (1024 * 1024)


def inspect_video(video_path):
    """Read basic video properties."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return {
            "readable": False,
            "fps": 0,
            "frames": 0,
            "width": 0,
            "height": 0,
            "duration": 0
        }

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    cap.release()

    return {
        "readable": True,
        "fps": round(fps, 2),
        "frames": frames,
        "width": width,
        "height": height,
        "duration": round(duration, 2)
    }


def identify_signer(relative_path):
    """
    Preliminary signer identification.

    Uses folder names and filenames as clues.
    These results must be verified against dataset annotations.
    """

    parts = relative_path.parts

    for part in parts[:-1]:
        name = part.lower()

        if any(key in name for key in [
            "signer", "subject", "user", "person", "participant"
        ]):
            return part

    filename = relative_path.stem

    import re

    match = re.search(
        r"(signer|subject|user|person|participant)[_-]?(\d+)",
        filename,
        re.IGNORECASE
    )

    if match:
        return match.group(0)

    return "UNKNOWN"


def audit_dataset(dataset_folder):

    print("\n" + "=" * 65)
    print("DATASET:", dataset_folder.name)
    print("=" * 65)

    all_files = []
    video_files = []
    annotation_files = []

    for file_path in dataset_folder.rglob("*"):

        if not file_path.is_file():
            continue

        all_files.append(file_path)

        if file_path.suffix.lower() in VIDEO_EXTENSIONS:
            video_files.append(file_path)

        elif file_path.suffix.lower() in ANNOTATION_EXTENSIONS:
            annotation_files.append(file_path)

    total_size = sum(
        file.stat().st_size for file in all_files
    ) / (1024 ** 3)

    print("Total files:", len(all_files))
    print("Video files:", len(video_files))
    print("Annotation / metadata candidates:", len(annotation_files))
    print("Total size: {:.2f} GB".format(total_size))

    extension_counts = Counter(
        file.suffix.lower() or "[no extension]"
        for file in all_files
    )

    print("\nFILE TYPES:")

    for extension, count in extension_counts.most_common():
        print(f"{extension}: {count}")

    print("\nVIDEO INSPECTION")

    video_records = []

    for index, video_path in enumerate(video_files, start=1):

        relative_path = video_path.relative_to(dataset_folder)

        properties = inspect_video(video_path)

        record = {
            "dataset": dataset_folder.name,
            "video_name": video_path.name,
            "relative_path": str(relative_path),
            "extension": video_path.suffix.lower(),
            "size_mb": round(get_file_size(video_path), 3),
            "signer_candidate": identify_signer(relative_path),
            **properties
        }

        video_records.append(record)

        if index % 100 == 0:
            print(f"Inspected {index}/{len(video_files)} videos")

    print("\nANNOTATION / METADATA CANDIDATES")

    for file_path in annotation_files:

        relative_path = file_path.relative_to(dataset_folder)

        if any(
            keyword in str(relative_path).lower()
            for keyword in METADATA_KEYWORDS
        ):
            print(
                relative_path,
                "|",
                round(get_file_size(file_path), 3),
                "MB"
            )

    output_file = RESULTS_DIR / (
        dataset_folder.name + "_video_inventory.csv"
    )

    if video_records:

        with open(
            output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=video_records[0].keys()
            )

            writer.writeheader()
            writer.writerows(video_records)

    readable = sum(
        1 for record in video_records
        if record["readable"]
    )

    signer_candidates = set(
        record["signer_candidate"]
        for record in video_records
        if record["signer_candidate"] != "UNKNOWN"
    )

    print("\nSUMMARY")
    print("Readable videos:", readable)
    print("Unreadable videos:", len(video_records) - readable)
    print("Potential signer identifiers:", len(signer_candidates))

    print("Inventory saved:", output_file)


def main():

    print("\n")
    print("*" * 65)
    print("       SIGNBRIDGE - DATASET AUDIT SYSTEM")
    print("*" * 65)

    if not DATASET_ROOT.exists():
        print("ERROR: Dataset directory not found!")
        return

    datasets = [
        folder for folder in DATASET_ROOT.iterdir()
        if folder.is_dir()
    ]

    if not datasets:
        print("ERROR: No dataset folders found inside datasets/raw/")
        return

    print("Datasets found:", len(datasets))

    for dataset_folder in datasets:
        audit_dataset(dataset_folder)

    print("\n" + "*" * 65)
    print("DATASET AUDIT COMPLETED")
    print("Results directory:", RESULTS_DIR)
    print("*" * 65)


if __name__ == "__main__":
    main()