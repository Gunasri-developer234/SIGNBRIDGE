
import cv2
import pandas as pd
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "sign project"

OUTPUT_PATH = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_PATH / "amrita_video_quality_report.csv"
SUMMARY_FILE = OUTPUT_PATH / "amrita_video_quality_summary.txt"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

# --------------------------------------------------
# VIDEO INSPECTION
# --------------------------------------------------

def inspect_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return {
            "Readable": False,
            "Width": None,
            "Height": None,
            "FPS": None,
            "Frame_Count": None,
            "Duration_Seconds": None,
            "File_Size_MB": round(video_path.stat().st_size / (1024 * 1024), 3),
            "Category": video_path.parent.name,
            "Filename": video_path.name,
            "Video_Path": str(video_path.relative_to(DATASET_PATH))
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = frame_count / fps if fps > 0 else None

    # Test whether at least one frame can be decoded
    success, frame = cap.read()
    readable = success and frame is not None

    cap.release()

    return {
        "Readable": readable,
        "Width": width,
        "Height": height,
        "FPS": round(fps, 3) if fps > 0 else None,
        "Frame_Count": frame_count,
        "Duration_Seconds": round(duration, 3) if duration else None,
        "File_Size_MB": round(video_path.stat().st_size / (1024 * 1024), 3),
        "Category": video_path.parent.name,
        "Filename": video_path.name,
        "Video_Path": str(video_path.relative_to(DATASET_PATH))
    }


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def main():

    print("\nAMRITA SLR VIDEO QUALITY AUDIT")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"Dataset folder not found: {DATASET_PATH}")
        return

    video_files = [
        path for path in DATASET_PATH.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print(f"\nTotal videos found: {len(video_files)}")
    print("\nInspecting videos. Please wait...\n")

    records = []

    for index, video_path in enumerate(video_files, start=1):
        records.append(inspect_video(video_path))

        if index % 50 == 0 or index == len(video_files):
            print(f"Processed {index}/{len(video_files)} videos")

    df = pd.DataFrame(records)

    df.to_csv(REPORT_FILE, index=False)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    readable_count = int(df["Readable"].sum())
    unreadable_count = len(df) - readable_count

    resolution_counts = (
        df.groupby(["Width", "Height"])
        .size()
        .sort_values(ascending=False)
    )

    fps_counts = (
        df["FPS"]
        .round(1)
        .value_counts()
        .sort_index()
    )

    duration_stats = df["Duration_Seconds"].describe()
    frame_stats = df["Frame_Count"].describe()

    category_counts = df.groupby("Category").size()

    summary_lines = [
        "AMRITA SLR VIDEO QUALITY AUDIT",
        "=" * 60,
        f"Total videos: {len(df)}",
        f"Readable videos: {readable_count}",
        f"Unreadable videos: {unreadable_count}",
        "",
        "RESOLUTION DISTRIBUTION",
        "-" * 40,
        resolution_counts.to_string(),
        "",
        "FPS DISTRIBUTION",
        "-" * 40,
        fps_counts.to_string(),
        "",
        "DURATION STATISTICS (SECONDS)",
        "-" * 40,
        duration_stats.to_string(),
        "",
        "FRAME COUNT STATISTICS",
        "-" * 40,
        frame_stats.to_string(),
        "",
        "CATEGORY VIDEO COUNTS",
        "-" * 40,
        category_counts.to_string(),
        "",
        f"Detailed report: {REPORT_FILE}"
    ]

    summary_text = "\n".join(summary_lines)

    SUMMARY_FILE.write_text(summary_text, encoding="utf-8")

    print("\n" + summary_text)

    print("\n" + "=" * 60)
    print("VIDEO QUALITY AUDIT COMPLETED")
    print(f"CSV report: {REPORT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()