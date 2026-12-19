import cv2
import pandas as pd
import numpy as np

from pathlib import Path
import re
import sys
import traceback


# ============================================================
# SIGNBRIDGE - ISL-CSLRT FRAME EXTRACTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_MANIFEST = (
    PROJECT_ROOT
    / "datasets"
    / "annotations"
    / "isl_cslrt_master_manifest.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_frames_5fps_256"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
)

REPORT_FILE = (
    REPORT_DIR
    / "isl_cslrt_frame_extraction_report.csv"
)

SUMMARY_FILE = (
    REPORT_DIR
    / "isl_cslrt_frame_extraction_summary.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_FPS = 5

MAX_FRAMES_PER_VIDEO = 32

IMAGE_SIZE = 256

JPEG_QUALITY = 85


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_filename(value):

    value = str(value).strip().lower()

    value = re.sub(r"[^a-z0-9_-]+", "_", value)

    value = value.strip("_")

    return value or "unknown"


def resize_with_padding(frame, size=256):

    height, width = frame.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Invalid frame dimensions.")

    scale = min(size / width, size / height)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    x_offset = (size - new_width) // 2
    y_offset = (size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def extract_frames(video_path, output_folder):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Unable to open video.")

    fps = capture.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise ValueError("Invalid FPS or frame count.")

    duration = total_frames / fps

    # Select frames at approximately 5 FPS.
    sampling_interval = max(1, round(fps / TARGET_FPS))

    frame_indices = list(
        range(0, total_frames, sampling_interval)
    )

    # Limit the number of frames per video.
    if len(frame_indices) > MAX_FRAMES_PER_VIDEO:

        positions = np.linspace(
            0,
            len(frame_indices) - 1,
            MAX_FRAMES_PER_VIDEO,
            dtype=int
        )

        frame_indices = [
            frame_indices[position]
            for position in positions
        ]

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_frames = 0
    errors = []

    for frame_number, frame_index in enumerate(frame_indices):

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = capture.read()

        if not success:
            errors.append(
                f"Could not read frame {frame_index}"
            )
            continue

        processed_frame = resize_with_padding(
            frame,
            IMAGE_SIZE
        )

        output_path = (
            output_folder
            / f"frame_{frame_number:03d}.jpg"
        )

        saved = cv2.imwrite(
            str(output_path),
            processed_frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]
        )

        if saved:
            saved_frames += 1
        else:
            errors.append(
                f"Could not save frame {frame_number}"
            )

    capture.release()

    return {
        "Original_FPS": round(fps, 3),
        "Original_Frame_Count": total_frames,
        "Original_Width": width,
        "Original_Height": height,
        "Duration_Seconds": round(duration, 3),
        "Expected_Sampled_Frames": len(frame_indices),
        "Extracted_Frames": saved_frames,
        "Extraction_Errors": len(errors),
        "Error_Details": " | ".join(errors)
    }


# ============================================================
# STEP 1: CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 65)
print("SIGNBRIDGE - ISL-CSLRT FRAME EXTRACTION")
print("=" * 65)

if not MASTER_MANIFEST.exists():

    raise FileNotFoundError(
        f"Master manifest not found:\n{MASTER_MANIFEST}"
    )

if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):

    raise FileExistsError(
        "\nThe output folder already contains files:\n"
        f"{OUTPUT_ROOT}\n\n"
        "To avoid overwriting previous work, rename or move "
        "that folder before running this script again."
    )


# ============================================================
# STEP 2: LOAD MASTER MANIFEST
# ============================================================

print("\nSTEP 1: Loading master manifest...")

manifest = pd.read_csv(MASTER_MANIFEST)

required_columns = [
    "Video_Path",
    "Mapping_Group",
    "Annotation_Status",
    "Current_Supervised_Set"
]

for column in required_columns:

    if column not in manifest.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )

print("Total manifest records:", len(manifest))


# ============================================================
# STEP 3: SELECT SUPERVISED VIDEOS
# ============================================================

print("\nSTEP 2: Selecting mapped videos...")

videos = manifest[
    (
        manifest["Mapping_Group"].astype(str).str.upper()
        == "MAPPED"
    )
    &
    (
        manifest["Annotation_Status"].astype(str).str.upper()
        == "VALID"
    )
    &
    (
        manifest["Current_Supervised_Set"].astype(str).str.upper()
        == "YES"
    )
].copy()

videos = videos.reset_index(drop=True)

print("Eligible videos:", len(videos))

if len(videos) == 0:

    raise ValueError(
        "No eligible mapped videos found."
    )


# ============================================================
# STEP 4: PREPARE OUTPUT DIRECTORY
# ============================================================

print("\nSTEP 3: Preparing output folders...")

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STEP 5: EXTRACT FRAMES
# ============================================================

print("\nSTEP 4: Extracting frames...")

results = []

total_extracted_frames = 0

for index, row in videos.iterrows():

    video_path = Path(
        str(row["Video_Path"])
    )

    filename = (
        str(row.get("Filename", video_path.name))
    )

    video_id = f"video_{index + 1:04d}"

    folder_name = (
        safe_filename(row.get("Sentence_Folder", "unknown"))
    )

    output_folder = (
        OUTPUT_ROOT
        / folder_name
        / video_id
    )

    print(
        f"\nProcessing {index + 1}/{len(videos)}: "
        f"{filename}"
    )

    record = {
        "Video_ID": video_id,
        "Video_Path": str(video_path),
        "Filename": filename,
        "Sentence_Folder": folder_name,
        "English_Sentence": row.get("English_Sentence", ""),
        "ISL_Gloss": row.get("ISL_Gloss", ""),
        "Output_Frame_Directory": str(output_folder),
        "Extraction_Status": "FAILED"
    }

    try:

        if not video_path.exists():

            raise FileNotFoundError(
                "Video file does not exist."
            )

        metadata = extract_frames(
            video_path,
            output_folder
        )

        record.update(metadata)

        if metadata["Extracted_Frames"] > 0:

            record["Extraction_Status"] = "SUCCESS"

        else:

            record["Extraction_Status"] = "FAILED"

        total_extracted_frames += (
            metadata["Extracted_Frames"]
        )

    except Exception as error:

        record["Error_Details"] = str(error)

        print("ERROR:", error)

    results.append(record)

    if (index + 1) % 25 == 0:

        print(
            f"\nProgress: {index + 1}/{len(videos)} videos"
        )

        print(
            f"Frames extracted so far: "
            f"{total_extracted_frames}"
        )


# ============================================================
# STEP 6: SAVE EXTRACTION REPORT
# ============================================================

print("\nSTEP 5: Saving extraction reports...")

report = pd.DataFrame(results)

report.to_csv(
    REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# STEP 7: GENERATE SUMMARY
# ============================================================

successful = int(
    (report["Extraction_Status"] == "SUCCESS").sum()
)

failed = int(
    (report["Extraction_Status"] == "FAILED").sum()
)

summary = pd.DataFrame([
    ("Eligible_Videos", len(videos)),
    ("Successful_Videos", successful),
    ("Failed_Videos", failed),
    ("Total_Extracted_Frames", total_extracted_frames),
    ("Target_FPS", TARGET_FPS),
    ("Maximum_Frames_Per_Video", MAX_FRAMES_PER_VIDEO),
    ("Output_Image_Size", f"{IMAGE_SIZE}x{IMAGE_SIZE}"),
    ("JPEG_Quality", JPEG_QUALITY)
], columns=["Metric", "Value"])

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# STEP 8: FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FRAME EXTRACTION COMPLETED")
print("=" * 65)

print("Eligible videos:", len(videos))
print("Successful videos:", successful)
print("Failed videos:", failed)
print("Total extracted frames:", total_extracted_frames)

print("\nFrame output directory:")
print(OUTPUT_ROOT)

print("\nExtraction report:")
print(REPORT_FILE)

print("\nSummary report:")
print(SUMMARY_FILE)

print("\nSIGNBRIDGE FRAME EXTRACTION FINISHED.")