from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import random

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS_FILE = (
    ROOT / "datasets" / "annotations"
    / "isl_cslrt_annotations.csv"
)

UNMAPPED_FILE = (
    ROOT / "results" / "dataset_audit"
    / "isl_cslrt_unmapped_videos.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "dataset_audit"
    / "visual_comparison_samples"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

NUMBER_OF_COMPARISONS = 10

FRAME_POSITIONS = [0.20, 0.50, 0.80]

IMAGE_WIDTH = 240
IMAGE_HEIGHT = 180

RANDOM_SEED = 42


# ============================================================
# EXTRACT THREE FRAMES
# ============================================================

def extract_frames(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return []

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frames = []

    for fraction in FRAME_POSITIONS:

        frame_number = min(
            int(total_frames * fraction),
            max(total_frames - 1, 0)
        )

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = capture.read()

        if not success:
            continue

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame)

        image.thumbnail(
            (IMAGE_WIDTH, IMAGE_HEIGHT)
        )

        # Fit image inside a fixed-size canvas.
        canvas = Image.new(
            "RGB",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            "white"
        )

        x = (IMAGE_WIDTH - image.width) // 2
        y = (IMAGE_HEIGHT - image.height) // 2

        canvas.paste(image, (x, y))

        frames.append(canvas)

    capture.release()

    return frames


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading video annotations...")

mapped_df = pd.read_csv(ANNOTATIONS_FILE)
unmapped_df = pd.read_csv(UNMAPPED_FILE)

mapped_df["Sentence_Folder"] = (
    mapped_df["Video_Path"]
    .apply(lambda x: Path(x).parent.name)
)

unmapped_df["Sentence_Folder"] = (
    unmapped_df["Video_Path"]
    .apply(lambda x: Path(x).parent.name)
)

print("Mapped videos:", len(mapped_df))
print("Unmapped videos:", len(unmapped_df))


# ============================================================
# SELECT TEN DIFFERENT SENTENCE FOLDERS
# ============================================================

print("\nSelecting representative sentence folders...")

common_folders = sorted(
    set(mapped_df["Sentence_Folder"])
    &
    set(unmapped_df["Sentence_Folder"])
)

if len(common_folders) < NUMBER_OF_COMPARISONS:
    raise ValueError(
        "Not enough sentence folders for comparison."
    )

random.seed(RANDOM_SEED)

selected_folders = sorted(
    random.sample(
        common_folders,
        NUMBER_OF_COMPARISONS
    )
)

print("Selected folders:", len(selected_folders))


# ============================================================
# CREATE COMPARISON SHEETS
# ============================================================

font = ImageFont.load_default()

for index, folder in enumerate(selected_folders, start=1):

    print(
        f"\nProcessing comparison "
        f"{index}/{NUMBER_OF_COMPARISONS}: {folder}"
    )

    mapped_group = mapped_df[
        mapped_df["Sentence_Folder"] == folder
    ].sort_values("Video_Path")

    unmapped_group = unmapped_df[
        unmapped_df["Sentence_Folder"] == folder
    ].sort_values("Video_Path")

    if mapped_group.empty or unmapped_group.empty:
        print("Skipping folder: missing video group")
        continue

    # Select one video from each group.
    mapped_video = Path(
        mapped_group.iloc[0]["Video_Path"]
    )

    unmapped_video = Path(
        unmapped_group.iloc[0]["Video_Path"]
    )

    mapped_frames = extract_frames(mapped_video)
    unmapped_frames = extract_frames(unmapped_video)

    if not mapped_frames or not unmapped_frames:
        print("Could not extract frames. Skipping.")
        continue

    # Create one comparison image.
    canvas_width = IMAGE_WIDTH * 3
    canvas_height = 480

    sheet = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    # Title
    draw.text(
        (10, 10),
        f"Sentence folder: {folder}",
        fill="black",
        font=font
    )

    # Group headings
    draw.text(
        (10, 40),
        f"MAPPED: {mapped_video.name}",
        fill="black",
        font=font
    )

    draw.text(
        (10, 245),
        f"UNMAPPED: {unmapped_video.name}",
        fill="black",
        font=font
    )

    # Mapped frames
    for frame_index, frame in enumerate(mapped_frames):

        x = frame_index * IMAGE_WIDTH
        sheet.paste(frame, (x, 60))

        draw.text(
            (x + 5, 225),
            f"Frame {frame_index + 1}",
            fill="black",
            font=font
        )

    # Unmapped frames
    for frame_index, frame in enumerate(unmapped_frames):

        x = frame_index * IMAGE_WIDTH
        sheet.paste(frame, (x, 265))

        draw.text(
            (x + 5, 440),
            f"Frame {frame_index + 1}",
            fill="black",
            font=font
        )

    output_file = (
        OUTPUT_DIR
        / f"comparison_{index:02d}.jpg"
    )

    sheet.save(
        output_file,
        quality=90
    )

    print("Saved:", output_file)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 55)
print("VISUAL COMPARISON COMPLETED")
print("=" * 55)

print("Output folder:", OUTPUT_DIR)

print(
    "Comparison images:",
    len(list(OUTPUT_DIR.glob("comparison_*.jpg")))
)

print("\nEach image contains:")
print("- 3 frames from one mapped video")
print("- 3 frames from one unmapped video")
print("- Both videos belong to the same sentence folder")