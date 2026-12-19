from pathlib import Path
from collections import Counter
import pandas as pd
import re

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "datasets" / "raw" / "sign project"

OUTPUT = ROOT / "results" / "dataset_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

KNOWN_NAMES = [
    "krishnaraj",
    "manideep",
    "nachiketh"
]


# --------------------------------------------------
# SIGNER CANDIDATE DETECTION
# --------------------------------------------------

def detect_candidate(filename):

    name = Path(filename).stem.lower()

    # Remove spaces, underscores and hyphens
    normalized = re.sub(r"[^a-z0-9]", "", name)

    for person in KNOWN_NAMES:
        if normalized.startswith(person):
            return person

    return "unknown"


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def main():

    print("\nAMRITA SLR DATASET VALIDATION")
    print("=" * 65)

    if not DATASET.exists():
        print("Dataset folder not found:", DATASET)
        return

    records = []

    folders = sorted(
        [p for p in DATASET.iterdir() if p.is_dir()]
    )

    print("\nTOTAL CATEGORY FOLDERS:", len(folders))

    for folder in folders:

        label = folder.name

        videos = [
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]

        for video in videos:

            records.append({
                "Label": label,
                "Filename": video.name,
                "Extension": video.suffix.lower(),
                "Size_MB": round(
                    video.stat().st_size / (1024 * 1024), 2
                ),
                "Possible_Signer": detect_candidate(video.name),
                "Relative_Path": str(video.relative_to(DATASET))
            })

    df = pd.DataFrame(records)

    # --------------------------------------------------
    # CATEGORY REPORT
    # --------------------------------------------------

    category_report = (
        df.groupby("Label")
        .agg(
            Video_Count=("Filename", "count"),
            Total_Size_MB=("Size_MB", "sum"),
            Unique_Extensions=("Extension", "nunique")
        )
        .reset_index()
    )

    category_report["Difference_From_16"] = (
        category_report["Video_Count"] - 16
    )

    category_report.to_csv(
        OUTPUT / "amrita_category_validation.csv",
        index=False
    )

    # --------------------------------------------------
    # SIGNER CANDIDATE REPORT
    # --------------------------------------------------

    signer_report = (
        df.groupby("Possible_Signer")
        .agg(
            Video_Count=("Filename", "count"),
            Categories=("Label", "nunique")
        )
        .reset_index()
    )

    signer_report.to_csv(
        OUTPUT / "amrita_signer_candidate_summary.csv",
        index=False
    )

    signer_category = pd.crosstab(
        df["Label"],
        df["Possible_Signer"]
    )

    signer_category.to_csv(
        OUTPUT / "amrita_signer_category_distribution.csv"
    )

    # --------------------------------------------------
    # FILE EXTENSION REPORT
    # --------------------------------------------------

    extension_report = (
        df["Extension"]
        .value_counts()
        .rename_axis("Extension")
        .reset_index(name="Video_Count")
    )

    extension_report.to_csv(
        OUTPUT / "amrita_extension_report.csv",
        index=False
    )

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\nDATASET SUMMARY")
    print("-" * 65)

    print("Total categories:", df["Label"].nunique())
    print("Total videos:", len(df))
    print("Expected categories: 50")
    print("Expected approximate videos per category: 16")

    print("\nCATEGORY VIDEO COUNTS")
    print("-" * 65)

    print(
        category_report[
            ["Label", "Video_Count", "Difference_From_16"]
        ].to_string(index=False)
    )

    print("\nCATEGORIES WITH COUNTS DIFFERENT FROM 16")
    print("-" * 65)

    print(
        category_report[
            category_report["Video_Count"] != 16
        ].to_string(index=False)
    )

    print("\nPOSSIBLE SIGNER SUMMARY")
    print("-" * 65)

    print(signer_report.to_string(index=False))

    print("\nFILE EXTENSIONS")
    print("-" * 65)

    print(extension_report.to_string(index=False))

    print("\nSIGNER CANDIDATES BY CATEGORY")
    print("-" * 65)

    print(signer_category.to_string())

    print("\nREPORTS SAVED")
    print("-" * 65)

    print("amrita_category_validation.csv")
    print("amrita_signer_candidate_summary.csv")
    print("amrita_signer_category_distribution.csv")
    print("amrita_extension_report.csv")

    print("\nVALIDATION COMPLETED")


if __name__ == "__main__":
    main()