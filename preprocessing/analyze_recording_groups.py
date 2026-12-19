from pathlib import Path
from collections import Counter
import pandas as pd
import cv2
import re

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets" / "raw" / "sign project"

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "verified_signer_candidates.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# VIDEO METADATA EXTRACTION
# --------------------------------------------------

def get_video_metadata(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return {
            "Readable": False,
            "Width": None,
            "Height": None,
            "FPS": None,
            "Frame_Count": None,
            "Duration_Seconds": None
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = (
        frame_count / fps
        if fps and fps > 0
        else None
    )

    cap.release()

    return {
        "Readable": True,
        "Width": width,
        "Height": height,
        "FPS": round(fps, 2) if fps else None,
        "Frame_Count": frame_count,
        "Duration_Seconds": round(duration, 2) if duration else None
    }


# --------------------------------------------------
# RECORDING GROUP CLASSIFICATION
# --------------------------------------------------

def classify_filename(filename):

    name = Path(filename).stem.lower()

    if re.match(r"^0403", name):
        return "Numbered_0403"

    if re.match(r"^krishnaraj", name):
        return "Krishnaraj_Named"

    if re.match(r"^manideep", name):
        return "Manideep_Named"

    if re.match(r"^nachiketh", name):
        return "Nachiketh_Named"

    if re.search(r"\d", name) and not re.search(r"[a-z]", name):
        return "Numeric_Only"

    if re.search(r"[a-z]", name):
        return "Label_Based"

    return "Other"


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("\nUNKNOWN VIDEO RECORDING ANALYSIS")
    print("=" * 60)

    if not INPUT_CSV.exists():
        print("Input signer report not found.")
        return

    if not DATASET_ROOT.exists():
        print("Dataset folder not found.")
        return

    df = pd.read_csv(INPUT_CSV)

    required_columns = {
        "Label",
        "Filename",
        "Possible_Signer"
    }

    if not required_columns.issubset(df.columns):
        print("Required columns are missing.")
        return

    unknown_df = df[
        df["Possible_Signer"].astype(str).str.lower() == "unknown"
    ].copy()

    print(f"Unknown videos to analyze: {len(unknown_df)}")

    records = []

    for index, row in unknown_df.iterrows():

        label = str(row["Label"])
        filename = str(row["Filename"])

        video_path = DATASET_ROOT / label / filename

        if not video_path.exists():

            records.append({
                "Label": label,
                "Filename": filename,
                "File_Exists": False
            })

            continue

        metadata = get_video_metadata(video_path)

        stat = video_path.stat()

        record = {
            "Label": label,
            "Filename": filename,
            "File_Exists": True,
            "File_Size_MB": round(stat.st_size / (1024 * 1024), 2),
            "Modified_Time": pd.Timestamp(
                stat.st_mtime, unit="s"
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "Filename_Group": classify_filename(filename),
            **metadata
        }

        records.append(record)

        if len(records) % 50 == 0:
            print(f"Processed {len(records)} videos...")

    results = pd.DataFrame(records)

    # Save individual video metadata
    metadata_path = OUTPUT_DIR / "unknown_recording_metadata.csv"

    results.to_csv(metadata_path, index=False)

    # --------------------------------------------------
    # GROUP SUMMARY
    # --------------------------------------------------

    valid = results[
        (results["File_Exists"] == True) &
        (results["Readable"] == True)
    ].copy()

    if valid.empty:
        print("No readable videos were found.")
        return

    summary = (
        valid.groupby(
            ["Filename_Group", "Width", "Height", "FPS"],
            dropna=False
        )
        .agg(
            Video_Count=("Filename", "count"),
            Average_Duration=("Duration_Seconds", "mean"),
            Average_Size_MB=("File_Size_MB", "mean")
        )
        .reset_index()
    )

    summary["Average_Duration"] = summary[
        "Average_Duration"
    ].round(2)

    summary["Average_Size_MB"] = summary[
        "Average_Size_MB"
    ].round(2)

    summary_path = OUTPUT_DIR / "unknown_recording_group_summary.csv"

    summary.to_csv(summary_path, index=False)

    # --------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------

    print("\nFILENAME GROUP DISTRIBUTION")
    print("-" * 60)

    print(
        valid["Filename_Group"]
        .value_counts()
        .to_string()
    )

    print("\nVIDEO RESOLUTION DISTRIBUTION")
    print("-" * 60)

    print(
        valid.groupby(["Width", "Height"])
        .size()
        .to_string()
    )

    print("\nFPS DISTRIBUTION")
    print("-" * 60)

    print(valid["FPS"].value_counts(dropna=False).to_string())

    print("\nRECORDING GROUP SUMMARY")
    print("-" * 60)

    print(summary.to_string(index=False))

    print("\nANALYSIS COMPLETED")
    print("-" * 60)

    print(f"Videos analyzed: {len(results)}")
    print(f"Readable videos: {len(valid)}")
    print(f"Metadata report: {metadata_path}")
    print(f"Group summary: {summary_path}")


if __name__ == "__main__":
    main()