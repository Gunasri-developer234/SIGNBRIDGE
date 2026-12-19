
import cv2
import math
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "sign project"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "amrita_contact_sheets"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SAMPLE_VIDEOS_PER_CATEGORY = 3

FRAME_POSITIONS = [0.20, 0.50, 0.80]

THUMBNAIL_WIDTH = 320
THUMBNAIL_HEIGHT = 180

BACKGROUND_COLOR = (245, 245, 245)
TEXT_COLOR = (20, 20, 20)

# --------------------------------------------------
# FRAME EXTRACTION
# --------------------------------------------------

def extract_frame(video_path, position):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    frame_number = min(
        int(total_frames * position),
        total_frames - 1
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    cap.release()

    if not success or frame is None:
        return None

    return frame


# --------------------------------------------------
# RESIZE FRAME WITHOUT DISTORTION
# --------------------------------------------------

def resize_frame(frame):

    height, width = frame.shape[:2]

    scale = min(
        THUMBNAIL_WIDTH / width,
        THUMBNAIL_HEIGHT / height
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    canvas = (
        BACKGROUND_COLOR[0]
        * __import__("numpy").ones(
            (THUMBNAIL_HEIGHT, THUMBNAIL_WIDTH, 3),
            dtype="uint8"
        )
    )

    canvas = canvas.astype("uint8")

    x_offset = (THUMBNAIL_WIDTH - new_width) // 2
    y_offset = (THUMBNAIL_HEIGHT - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


# --------------------------------------------------
# TEXT LABEL
# --------------------------------------------------

def add_label(image, text):

    cv2.putText(
        image,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        TEXT_COLOR,
        1,
        cv2.LINE_AA
    )

    return image


# --------------------------------------------------
# CREATE CATEGORY CONTACT SHEET
# --------------------------------------------------

def create_contact_sheet(category_path):

    videos = sorted([
        path for path in category_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ])

    if not videos:
        print(f"No videos found in {category_path.name}")
        return None

    # Select up to three evenly spaced videos
    sample_count = min(
        SAMPLE_VIDEOS_PER_CATEGORY,
        len(videos)
    )

    if sample_count == 1:
        selected_videos = [videos[0]]
    else:
        indices = [
            round(i * (len(videos) - 1) / (sample_count - 1))
            for i in range(sample_count)
        ]

        selected_videos = [videos[i] for i in indices]

    rows = []
    extracted_count = 0

    for video_index, video_path in enumerate(
        selected_videos,
        start=1
    ):

        row_frames = []

        for frame_index, position in enumerate(
            FRAME_POSITIONS,
            start=1
        ):

            frame = extract_frame(video_path, position)

            if frame is None:
                thumbnail = (
                    __import__("numpy").zeros(
                        (THUMBNAIL_HEIGHT, THUMBNAIL_WIDTH, 3),
                        dtype="uint8"
                    )
                )

                add_label(
                    thumbnail,
                    f"Frame {frame_index}: EXTRACTION FAILED"
                )

            else:
                thumbnail = resize_frame(frame)

                add_label(
                    thumbnail,
                    f"Video {video_index} - Frame {frame_index}"
                )

                extracted_count += 1

            row_frames.append(thumbnail)

        rows.append(cv2.hconcat(row_frames))

    contact_sheet = cv2.vconcat(rows)

    # Add category heading
    heading = (
        __import__("numpy").ones(
            (45, contact_sheet.shape[1], 3),
            dtype="uint8"
        )
        * 245
    )

    cv2.putText(
        heading,
        f"AMRITA SLR CATEGORY: {category_path.name}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        TEXT_COLOR,
        2,
        cv2.LINE_AA
    )

    final_sheet = cv2.vconcat([
        heading,
        contact_sheet
    ])

    safe_name = "".join(
        character if character.isalnum() or character in "-_"
        else "_"
        for character in category_path.name
    )

    output_file = OUTPUT_PATH / f"{safe_name}.jpg"

    cv2.imwrite(
        str(output_file),
        final_sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    return {
        "Category": category_path.name,
        "Total_Videos": len(videos),
        "Sampled_Videos": len(selected_videos),
        "Extracted_Frames": extracted_count,
        "Contact_Sheet": str(output_file)
    }


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\nAMRITA SLR VISUAL INSPECTION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"Dataset folder not found: {DATASET_PATH}")
        return

    category_folders = sorted([
        path for path in DATASET_PATH.iterdir()
        if path.is_dir()
    ])

    print(f"Categories found: {len(category_folders)}")
    print("\nGenerating contact sheets...\n")

    records = []

    for index, category_path in enumerate(
        category_folders,
        start=1
    ):

        result = create_contact_sheet(category_path)

        if result:
            records.append(result)

        print(
            f"Processed {index}/{len(category_folders)}: "
            f"{category_path.name}"
        )

    report = pd.DataFrame(records)

    report_file = OUTPUT_PATH / "contact_sheet_inventory.csv"

    report.to_csv(report_file, index=False)

    print("\n" + "=" * 60)
    print("VISUAL INSPECTION GENERATION COMPLETED")
    print(f"Categories processed: {len(records)}")
    print(
        f"Sample videos: "
        f"{report['Sampled_Videos'].sum()}"
    )
    print(
        f"Frames extracted: "
        f"{report['Extracted_Frames'].sum()}"
    )
    print(f"\nOutput folder:\n{OUTPUT_PATH}")
    print(f"\nInventory report:\n{report_file}")


if __name__ == "__main__":
    main()
