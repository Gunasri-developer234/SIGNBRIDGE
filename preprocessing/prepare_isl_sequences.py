import re
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# SIGNBRIDGE - LANDMARK SEQUENCE PREPARATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_landmarks"
    / "isl_cslrt_landmarks.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_sequences"
)

REPORT_DIR = PROJECT_ROOT / "results" / "dataset_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FRAMES = 32

POSE_LANDMARKS = 33
HAND_LANDMARKS = 21

EXPECTED_VIDEOS = 492

# Output dimensions:
# Pose: 33 landmarks x 4 values = 132
# Left hand: 21 landmarks x 3 values = 63
# Right hand: 21 landmarks x 3 values = 63
# Detection flags: 3
#
# Total = 261 features per frame.

FEATURE_DIMENSION = 261

EPSILON = 1e-6


# ============================================================
# COLUMN DEFINITIONS
# ============================================================

def get_pose_columns():
    return [
        f"pose_{i}_{axis}"
        for i in range(POSE_LANDMARKS)
        for axis in ["x", "y", "z", "visibility"]
    ]


def get_hand_columns(side):
    return [
        f"{side}_hand_{i}_{axis}"
        for i in range(HAND_LANDMARKS)
        for axis in ["x", "y", "z"]
    ]


# ============================================================
# FRAME ORDERING
# ============================================================

def frame_number(frame_name):

    match = re.search(r"(\d+)", str(frame_name))

    if match:
        return int(match.group(1))

    return -1


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_pose(row):

    """
    Normalize pose coordinates relative to shoulder midpoint
    and shoulder width.

    Visibility values are retained separately.
    """

    pose = np.zeros((POSE_LANDMARKS, 4), dtype=np.float32)

    for i in range(POSE_LANDMARKS):

        values = []

        for axis in ["x", "y", "z", "visibility"]:

            value = row.get(f"pose_{i}_{axis}", np.nan)

            try:
                value = float(value)
            except (TypeError, ValueError):
                value = np.nan

            values.append(value)

        pose[i] = values

    # Pose coordinates are usable only when pose was detected
    # and the required shoulder landmarks are available.

    left_shoulder = pose[11, :3]
    right_shoulder = pose[12, :3]

    if not np.isfinite(left_shoulder).all():
        return np.zeros((POSE_LANDMARKS, 4), dtype=np.float32)

    if not np.isfinite(right_shoulder).all():
        return np.zeros((POSE_LANDMARKS, 4), dtype=np.float32)

    center = (left_shoulder + right_shoulder) / 2.0

    shoulder_width = np.linalg.norm(
        left_shoulder[:2] - right_shoulder[:2]
    )

    if not np.isfinite(shoulder_width) or shoulder_width < EPSILON:
        return np.zeros((POSE_LANDMARKS, 4), dtype=np.float32)

    coordinates = pose[:, :3]

    valid = np.isfinite(coordinates).all(axis=1)

    normalized = np.zeros((POSE_LANDMARKS, 3), dtype=np.float32)

    normalized[valid] = (
        coordinates[valid] - center
    ) / shoulder_width

    visibility = pose[:, 3]

    valid_visibility = np.isfinite(visibility)

    normalized_visibility = np.zeros(
        POSE_LANDMARKS,
        dtype=np.float32
    )

    normalized_visibility[valid_visibility] = np.clip(
        visibility[valid_visibility],
        0.0,
        1.0
    )

    result = np.column_stack(
        [normalized, normalized_visibility]
    )

    result = np.nan_to_num(
        result,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return result.astype(np.float32)


def normalize_hand(row, side):

    """
    Convert hand landmarks into wrist-relative coordinates.

    Missing hands remain zero-filled. Their detection status
    is preserved separately through detection masks.
    """

    hand = np.zeros((HAND_LANDMARKS, 3), dtype=np.float32)

    detected = row.get(
        f"{side.capitalize()}_Hand_Detected",
        False
    )

    if str(detected).lower() not in ["true", "1"]:
        return hand

    for i in range(HAND_LANDMARKS):

        for j, axis in enumerate(["x", "y", "z"]):

            value = row.get(
                f"{side}_hand_{i}_{axis}",
                np.nan
            )

            try:
                hand[i, j] = float(value)
            except (TypeError, ValueError):
                hand[i, j] = np.nan

    wrist = hand[0].copy()

    if not np.isfinite(wrist).all():
        return np.zeros_like(hand)

    valid = np.isfinite(hand).all(axis=1)

    normalized = np.zeros_like(hand)

    normalized[valid] = hand[valid] - wrist

    # Wrist-relative coordinates preserve finger configuration.
    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return normalized.astype(np.float32)


# ============================================================
# DETECTION FLAGS
# ============================================================

def detection_flag(row, column):

    value = row.get(column, False)

    return float(
        str(value).lower() in ["true", "1"]
    )


# ============================================================
# CREATE FRAME FEATURES
# ============================================================

def create_frame_features(row):

    pose = normalize_pose(row)

    left_hand = normalize_hand(row, "left")

    right_hand = normalize_hand(row, "right")

    pose_detected = detection_flag(
        row,
        "Pose_Detected"
    )

    left_detected = detection_flag(
        row,
        "Left_Hand_Detected"
    )

    right_detected = detection_flag(
        row,
        "Right_Hand_Detected"
    )

    # Flatten all landmark groups

    pose_features = pose.flatten()

    left_features = left_hand.flatten()

    right_features = right_hand.flatten()

    detection_features = np.array(
        [
            pose_detected,
            left_detected,
            right_detected
        ],
        dtype=np.float32
    )

    features = np.concatenate(
        [
            pose_features,
            left_features,
            right_features,
            detection_features
        ]
    )

    return features.astype(np.float32)


# ============================================================
# TEMPORAL RESAMPLING
# ============================================================

def resample_sequence(sequence, target_length):

    """
    Resample a variable-length sequence to a fixed number
    of frames using linear interpolation.

    Detection flags are resampled using nearest-neighbour
    selection to avoid fractional detection values.
    """

    original_length = len(sequence)

    if original_length == 0:
        raise ValueError("Empty sequence encountered.")

    if original_length == target_length:
        return sequence.astype(np.float32)

    old_positions = np.linspace(
        0,
        1,
        original_length
    )

    new_positions = np.linspace(
        0,
        1,
        target_length
    )

    output = np.zeros(
        (target_length, FEATURE_DIMENSION),
        dtype=np.float32
    )

    # Interpolate continuous landmark features.
    output[:, :258] = np.column_stack(
        [
            np.interp(
                new_positions,
                old_positions,
                sequence[:, feature_index]
            )
            for feature_index in range(258)
        ]
    )

    # Preserve binary detection indicators.
    nearest_indices = np.rint(
        new_positions * (original_length - 1)
    ).astype(int)

    output[:, 258:261] = sequence[
        nearest_indices,
        258:261
    ]

    return output


# ============================================================
# MAIN PROCESS
# ============================================================

def main():

    print("\nSIGNBRIDGE - SEQUENCE PREPARATION")
    print("=" * 55)

    if not INPUT_FILE.exists():
        print("ERROR: Landmark CSV not found.")
        print(INPUT_FILE)
        return

    print("\nSTEP 1: Loading landmark dataset...")

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    required_columns = [
        "Video_ID",
        "Sentence_Folder",
        "Frame_Name",
        "Pose_Detected",
        "Left_Hand_Detected",
        "Right_Hand_Detected"
    ]

    required_columns += get_pose_columns()
    required_columns += get_hand_columns("left")
    required_columns += get_hand_columns("right")

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Total landmark frames:", len(df))
    print("Total videos:", df["Video_ID"].nunique())

    print("\nSTEP 2: Preparing video sequences...")

    sequences = []
    metadata = []

    failed_videos = []

    grouped = df.groupby(
        "Video_ID",
        sort=True
    )

    for count, (video_id, group) in enumerate(
        grouped,
        start=1
    ):

        try:

            group = group.copy()

            group["_Frame_Order"] = group[
                "Frame_Name"
            ].apply(frame_number)

            group = group.sort_values(
                "_Frame_Order"
            )

            sentence_folder = group[
                "Sentence_Folder"
            ].iloc[0]

            # Construct one feature vector per frame.

            frame_features = np.stack(
                [
                    create_frame_features(row)
                    for _, row in group.iterrows()
                ]
            )

            # Convert to fixed-length sequence.

            fixed_sequence = resample_sequence(
                frame_features,
                TARGET_FRAMES
            )

            if fixed_sequence.shape != (
                TARGET_FRAMES,
                FEATURE_DIMENSION
            ):
                raise ValueError(
                    "Unexpected sequence dimensions."
                )

            if not np.isfinite(fixed_sequence).all():
                raise ValueError(
                    "Non-finite values in final sequence."
                )

            sequences.append(fixed_sequence)

            metadata.append(
                {
                    "Video_ID": video_id,
                    "Sentence_Folder": sentence_folder,
                    "Original_Frame_Count": len(group),
                    "Prepared_Frame_Count": TARGET_FRAMES,
                    "Feature_Dimension": FEATURE_DIMENSION,
                    "Sequence_Status": "SUCCESS"
                }
            )

            if count % 50 == 0:
                print(
                    f"Processed {count}/{len(grouped)} videos"
                )

        except Exception as error:

            failed_videos.append(
                {
                    "Video_ID": video_id,
                    "Error": str(error)
                }
            )

            print(
                f"FAILED: {video_id} - {error}"
            )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    print("\nSTEP 3: Saving prepared sequences...")

    if sequences:

        sequence_array = np.stack(
            sequences
        ).astype(np.float32)

        sequence_file = (
            OUTPUT_DIR / "isl_sequences.npy"
        )

        np.save(
            sequence_file,
            sequence_array
        )

        print("Sequence file saved:", sequence_file)

    else:

        raise RuntimeError(
            "No sequences were successfully prepared."
        )

    metadata_df = pd.DataFrame(metadata)

    metadata_file = (
        OUTPUT_DIR / "isl_sequence_metadata.csv"
    )

    metadata_df.to_csv(
        metadata_file,
        index=False
    )

    failed_df = pd.DataFrame(failed_videos)

    failed_file = (
        REPORT_DIR / "isl_sequence_preparation_failures.csv"
    )

    failed_df.to_csv(
        failed_file,
        index=False
    )

    # ========================================================
    # QUALITY REPORT
    # ========================================================

    print("\nSTEP 4: Quality checks...")

    total_sequences = len(sequence_array)

    expected_shape = (
        total_sequences,
        TARGET_FRAMES,
        FEATURE_DIMENSION
    )

    shape_passed = (
        sequence_array.shape == expected_shape
    )

    finite_passed = np.isfinite(
        sequence_array
    ).all()

    video_count_passed = (
        total_sequences == EXPECTED_VIDEOS
    )

    report = pd.DataFrame(
        [
            {
                "Total_Sequences": total_sequences,
                "Expected_Videos": EXPECTED_VIDEOS,
                "Target_Frames": TARGET_FRAMES,
                "Feature_Dimension": FEATURE_DIMENSION,
                "Array_Shape": str(sequence_array.shape),
                "Shape_Check": shape_passed,
                "Finite_Value_Check": finite_passed,
                "Video_Count_Check": video_count_passed,
                "Failed_Videos": len(failed_videos),
                "Overall_Status": (
                    "PASSED"
                    if (
                        shape_passed
                        and finite_passed
                        and video_count_passed
                        and len(failed_videos) == 0
                    )
                    else "REVIEW REQUIRED"
                )
            }
        ]
    )

    report_file = (
        REPORT_DIR / "isl_sequence_preparation_summary.csv"
    )

    report.to_csv(
        report_file,
        index=False
    )

    print("\nSEQUENCE PREPARATION SUMMARY")
    print("-" * 45)

    print("Successful sequences:", total_sequences)
    print("Failed videos:", len(failed_videos))
    print("Array shape:", sequence_array.shape)
    print("Expected shape:", expected_shape)
    print("All values finite:", finite_passed)
    print("Video count check:", video_count_passed)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSummary report:")
    print(report_file)

    print(
        "\nOVERALL STATUS:",
        report.iloc[0]["Overall_Status"]
    )

    print("\nSIGNBRIDGE SEQUENCE PREPARATION FINISHED.")


if __name__ == "__main__":
    main()