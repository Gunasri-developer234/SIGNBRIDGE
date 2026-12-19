
import cv2
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "sign project"

OUTPUT_PATH = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_PATH / "amrita_frame_integrity_report.csv"
SUMMARY_FILE = OUTPUT_PATH / "amrita_frame_integrity_summary.txt"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


# --------------------------------------------------
# FULL FRAME DECODING
# --------------------------------------------------

def inspect_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    file_size = round(
        video_path.stat().st_size / (1024 * 1024), 3
    )

    if not cap.isOpened():
        return {
            "Filename": video_path.name,
            "Category": video_path.parent.name,
            "Video_Path": str(video_path.relative_to(DATASET_PATH)),
            "Video_Opened": False,
            "Reported_Frames": None,
            "Decoded_Frames": 0,
            "Failed_Reads": None,
            "Frame_Mismatch": None,
            "Integrity_Status": "OPEN_FAILED",
            "File_Size_MB": file_size
        }

    reported_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    decoded_frames = 0
    failed_reads = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame is None:
            failed_reads += 1
        else:
            decoded_frames += 1

    cap.release()

    mismatch = decoded_frames != reported_frames

    if decoded_frames == 0:
        status = "NO_FRAMES_DECODED"
    elif mismatch:
        status = "FRAME_COUNT_MISMATCH"
    elif failed_reads > 0:
        status = "FAILED_READS"
    else:
        status = "PASS"

    return {
        "Filename": video_path.name,
        "Category": video_path.parent.name,
        "Video_Path": str(video_path.relative_to(DATASET_PATH)),
        "Video_Opened": True,
        "Reported_Frames": reported_frames,
        "Decoded_Frames": decoded_frames,
        "Failed_Reads": failed_reads,
        "Frame_Mismatch": mismatch,
        "Integrity_Status": status,
        "File_Size_MB": file_size
    }


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def main():

    print("\nAMRITA SLR FULL-FRAME INTEGRITY AUDIT")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"Dataset folder not found: {DATASET_PATH}")
        return

    video_files = [
        path for path in DATASET_PATH.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print(f"\nTotal videos found: {len(video_files)}")
    print("\nDecoding every frame. Please wait...\n")

    records = []

    for index, video_path in enumerate(video_files, start=1):

        records.append(inspect_video(video_path))

        if index % 25 == 0 or index == len(video_files):
            print(f"Processed {index}/{len(video_files)} videos")

    df = pd.DataFrame(records)

    df.to_csv(REPORT_FILE, index=False)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    status_counts = df["Integrity_Status"].value_counts()

    passed = int((df["Integrity_Status"] == "PASS").sum())
    failed = len(df) - passed

    total_reported = df["Reported_Frames"].fillna(0).sum()
    total_decoded = df["Decoded_Frames"].sum()

    summary = [
        "AMRITA SLR FULL-FRAME INTEGRITY AUDIT",
        "=" * 60,
        f"Total videos: {len(df)}",
        f"Videos passing integrity check: {passed}",
        f"Videos requiring investigation: {failed}",
        "",
        "INTEGRITY STATUS DISTRIBUTION",
        "-" * 40,
        status_counts.to_string(),
        "",
        "FRAME STATISTICS",
        "-" * 40,
        f"Total reported frames: {int(total_reported)}",
        f"Total successfully decoded frames: {int(total_decoded)}",
        f"Frame count difference: {int(total_reported - total_decoded)}",
        "",
        "DETAILED REPORT",
        "-" * 40,
        str(REPORT_FILE)
    ]

    summary_text = "\n".join(summary)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8"
    )

    print("\n" + summary_text)

    print("\n" + "=" * 60)
    print("FULL-FRAME INTEGRITY AUDIT COMPLETED")
    print(f"CSV report: {REPORT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()