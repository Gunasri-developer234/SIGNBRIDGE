
from pathlib import Path
from collections import Counter
import pandas as pd
import cv2

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus"
)

VIDEO_ROOT = DATASET_ROOT / "Videos_Sentence_Level"

UNMAPPED_FILE = (
    PROJECT_ROOT / "results" / "dataset_audit"
    / "isl_cslrt_unmapped_videos.csv"
)

ANNOTATION_FILE = (
    PROJECT_ROOT / "datasets" / "annotations"
    / "isl_cslrt_annotations.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_REPORT = OUTPUT_DIR / "isl_unmapped_video_details.csv"
FOLDER_REPORT = OUTPUT_DIR / "isl_unmapped_folder_summary.csv"
PROPERTY_REPORT = OUTPUT_DIR / "isl_unmapped_video_properties.csv"


# ============================================================
# VIDEO EXTENSIONS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv"
}


# ============================================================
# CHECK INPUT FILES
# ============================================================

print("\nISL-CSLRT UNMAPPED VIDEO INVESTIGATION")
print("=" * 70)

for path in [DATASET_ROOT, VIDEO_ROOT, UNMAPPED_FILE, ANNOTATION_FILE]:

    if not path.exists():
        raise FileNotFoundError(f"Required file or folder not found:\n{path}")

print("All required files found.")


# ============================================================
# LOAD DATA
# ============================================================

unmapped_df = pd.read_csv(UNMAPPED_FILE)
annotations_df = pd.read_csv(ANNOTATION_FILE)

print(f"\nUnmapped video records: {len(unmapped_df)}")
print(f"Mapped annotation records: {len(annotations_df)}")


# ============================================================
# IDENTIFY MAPPED SENTENCE FOLDERS
# ============================================================

mapped_folders = set()

for path_value in annotations_df["Video_Path"].dropna():

    path = Path(str(path_value))

    if path.parent.exists():
        mapped_folders.add(path.parent.resolve())


print(f"Mapped sentence folders: {len(mapped_folders)}")


# ============================================================
# INSPECT EACH UNMAPPED VIDEO
# ============================================================

print("\nInspecting video properties...")
print("This may take a few minutes.")

details = []

for index, row in unmapped_df.iterrows():

    video_path = Path(str(row["Video_Path"]))

    if not video_path.is_absolute():
        video_path = (PROJECT_ROOT / video_path).resolve()

    record = {
        "Video_Path": str(video_path),
        "Filename": video_path.name,
        "Extension": video_path.suffix.lower(),
        "Parent_Folder": video_path.parent.name,
        "Relative_Path": str(
            video_path.relative_to(PROJECT_ROOT)
        ) if video_path.exists() else "",
        "File_Exists": video_path.is_file(),
        "File_Size_MB": None,
        "Width": None,
        "Height": None,
        "FPS": None,
        "Frame_Count": None,
        "Duration_Seconds": None,
        "Resolution_Group": "UNKNOWN",
        "Parent_Folder_Has_Mapped_Videos": False,
        "Video_Readable": False,
        "Inspection_Error": ""
    }

    if not video_path.is_file():

        record["Inspection_Error"] = "FILE_NOT_FOUND"
        details.append(record)
        continue

    record["File_Size_MB"] = round(
        video_path.stat().st_size / (1024 * 1024), 2
    )

    record["Parent_Folder_Has_Mapped_Videos"] = (
        video_path.parent.resolve() in mapped_folders
    )

    try:

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            record["Inspection_Error"] = "VIDEO_OPEN_FAILED"
            cap.release()
            details.append(record)
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = (
            frame_count / fps
            if fps and fps > 0
            else None
        )

        record["Width"] = width
        record["Height"] = height
        record["FPS"] = round(fps, 3) if fps else None
        record["Frame_Count"] = frame_count
        record["Duration_Seconds"] = (
            round(duration, 3) if duration is not None else None
        )

        record["Video_Readable"] = True

        if width == 240 and height == 320:
            record["Resolution_Group"] = "240x320_PORTRAIT"

        elif width == 1920 and height == 1080:
            record["Resolution_Group"] = "1920x1080_LANDSCAPE"

        else:
            record["Resolution_Group"] = f"{width}x{height}"

        cap.release()

    except Exception as error:

        record["Inspection_Error"] = str(error)

    details.append(record)

    if (index + 1) % 25 == 0:
        print(f"Inspected {index + 1}/{len(unmapped_df)} videos")


# ============================================================
# SAVE DETAILED REPORT
# ============================================================

details_df = pd.DataFrame(details)

details_df.to_csv(DETAIL_REPORT, index=False)


# ============================================================
# FOLDER SUMMARY
# ============================================================

folder_summary = (
    details_df.groupby("Parent_Folder")
    .agg(
        Video_Count=("Filename", "count"),
        Readable_Videos=("Video_Readable", "sum"),
        Total_Size_MB=("File_Size_MB", "sum"),
        Resolution_Groups=("Resolution_Group",
                           lambda x: ", ".join(sorted(set(x)))),
        Has_Mapped_Videos=("Parent_Folder_Has_Mapped_Videos", "any")
    )
    .reset_index()
)

folder_summary["Total_Size_MB"] = (
    folder_summary["Total_Size_MB"].round(2)
)

folder_summary.to_csv(FOLDER_REPORT, index=False)


# ============================================================
# VIDEO PROPERTY SUMMARY
# ============================================================

property_summary = (
    details_df.groupby("Resolution_Group")
    .agg(
        Video_Count=("Filename", "count"),
        Readable_Videos=("Video_Readable", "sum"),
        Average_FPS=("FPS", "mean"),
        Average_Duration=("Duration_Seconds", "mean"),
        Average_Size_MB=("File_Size_MB", "mean")
    )
    .reset_index()
)

property_summary.to_csv(PROPERTY_REPORT, index=False)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("UNMAPPED VIDEO INVESTIGATION SUMMARY")
print("=" * 70)

print(f"Total unmapped videos: {len(details_df)}")

print(
    f"Existing video files: "
    f"{details_df['File_Exists'].sum()}"
)

print(
    f"Readable videos: "
    f"{details_df['Video_Readable'].sum()}"
)

print(
    f"Unreadable videos: "
    f"{(~details_df['Video_Readable']).sum()}"
)

print("\nRESOLUTION DISTRIBUTION")
print("-" * 70)

print(
    details_df["Resolution_Group"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nPARENT FOLDER DISTRIBUTION")
print("-" * 70)

print(
    folder_summary[
        ["Parent_Folder", "Video_Count", "Has_Mapped_Videos"]
    ].to_string(index=False)
)

print("\nMAPPED FOLDER COMPARISON")
print("-" * 70)

print(
    details_df["Parent_Folder_Has_Mapped_Videos"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nOUTPUT REPORTS")
print("-" * 70)

print(f"Detailed report: {DETAIL_REPORT}")
print(f"Folder summary: {FOLDER_REPORT}")
print(f"Property summary: {PROPERTY_REPORT}")

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Original videos and annotations were not modified.")
print("=" * 70)
