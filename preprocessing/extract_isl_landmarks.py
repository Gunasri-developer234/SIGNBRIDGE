import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path
import traceback


# ============================================================
# SIGNBRIDGE - MEDIAPIPE LANDMARK EXTRACTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_frames_5fps_256"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_landmarks"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
)

FRAME_REPORT = (
    REPORT_DIR
    / "isl_cslrt_landmark_frame_report.csv"
)

VIDEO_REPORT = (
    REPORT_DIR
    / "isl_cslrt_landmark_video_report.csv"
)

SUMMARY_REPORT = (
    REPORT_DIR
    / "isl_cslrt_landmark_summary.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

POSE_POINTS = 33
HAND_POINTS = 21

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================

mp_holistic = mp.solutions.holistic


# ============================================================
# CREATE LANDMARK COLUMN NAMES
# ============================================================

def create_landmark_columns():

    columns = []

    # Body pose landmarks
    for i in range(POSE_POINTS):

        columns.extend([
            f"pose_{i}_x",
            f"pose_{i}_y",
            f"pose_{i}_z",
            f"pose_{i}_visibility"
        ])

    # Left and right hand landmarks
    for hand in ["left_hand", "right_hand"]:

        for i in range(HAND_POINTS):

            columns.extend([
                f"{hand}_{i}_x",
                f"{hand}_{i}_y",
                f"{hand}_{i}_z"
            ])

    return columns


LANDMARK_COLUMNS = create_landmark_columns()


# ============================================================
# EXTRACT LANDMARK COORDINATES
# ============================================================

def get_landmark_values(landmarks, count, include_visibility=False):

    values = []

    if landmarks is None:

        if include_visibility:

            values = [None] * (count * 4)

        else:

            values = [None] * (count * 3)

        return values

    for landmark in landmarks.landmark:

        values.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

        if include_visibility:

            values.append(
                getattr(landmark, "visibility", None)
            )

    expected_count = count * (
        4 if include_visibility else 3
    )

    # Protect against unexpected landmark counts.
    if len(values) < expected_count:

        values.extend(
            [None] * (expected_count - len(values))
        )

    return values[:expected_count]


# ============================================================
# PROCESS ONE VIDEO FRAME FOLDER
# ============================================================

def process_video_folder(video_folder):

    frame_records = []

    frame_paths = sorted(
        [
            path
            for path in video_folder.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    if not frame_paths:

        return frame_records, {
            "Total_Frames": 0,
            "Processed_Frames": 0,
            "Pose_Detected_Frames": 0,
            "Left_Hand_Detected_Frames": 0,
            "Right_Hand_Detected_Frames": 0,
            "Errors": 0,
            "Status": "NO_FRAMES"
        }

    pose_detected = 0
    left_detected = 0
    right_detected = 0
    errors = 0

    with mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5
    ) as holistic:

        for frame_path in frame_paths:

            try:

                image = cv2.imread(str(frame_path))

                if image is None:

                    raise ValueError("Unable to read image.")

                image_rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                results = holistic.process(image_rgb)

                pose = results.pose_landmarks
                left_hand = results.left_hand_landmarks
                right_hand = results.right_hand_landmarks

                if pose is not None:
                    pose_detected += 1

                if left_hand is not None:
                    left_detected += 1

                if right_hand is not None:
                    right_detected += 1

                record = {
                    "Video_ID": video_folder.name,
                    "Sentence_Folder": video_folder.parent.name,
                    "Frame_Name": frame_path.name,
                    "Frame_Path": str(frame_path),
                    "Pose_Detected": pose is not None,
                    "Left_Hand_Detected": left_hand is not None,
                    "Right_Hand_Detected": right_hand is not None
                }

                record_values = []

                record_values.extend(
                    get_landmark_values(
                        pose,
                        POSE_POINTS,
                        include_visibility=True
                    )
                )

                record_values.extend(
                    get_landmark_values(
                        left_hand,
                        HAND_POINTS
                    )
                )

                record_values.extend(
                    get_landmark_values(
                        right_hand,
                        HAND_POINTS
                    )
                )

                record.update(
                    dict(zip(LANDMARK_COLUMNS, record_values))
                )

                frame_records.append(record)

            except Exception as error:

                errors += 1

                print(
                    f"Frame error: {frame_path.name} - {error}"
                )

    processed = len(frame_records)

    return frame_records, {
        "Total_Frames": len(frame_paths),
        "Processed_Frames": processed,
        "Pose_Detected_Frames": pose_detected,
        "Left_Hand_Detected_Frames": left_detected,
        "Right_Hand_Detected_Frames": right_detected,
        "Errors": errors,
        "Status": "SUCCESS" if processed > 0 else "FAILED"
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("SIGNBRIDGE - MEDIAPIPE LANDMARK EXTRACTION")
    print("=" * 65)

    if not INPUT_ROOT.exists():

        raise FileNotFoundError(
            f"Input directory not found:\n{INPUT_ROOT}"
        )

    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):

        raise FileExistsError(
            f"\nOutput folder already contains files:\n{OUTPUT_ROOT}\n"
            "Rename or move it before running again."
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    video_folders = sorted(
        [
            folder
            for folder in INPUT_ROOT.rglob("*")
            if folder.is_dir()
            and folder.name.startswith("video_")
        ]
    )

    print("\nVideo folders found:", len(video_folders))

    if not video_folders:

        raise ValueError(
            "No video frame folders were found."
        )

    all_frame_records = []
    video_records = []

    # --------------------------------------------------------
    # PROCESS EACH VIDEO
    # --------------------------------------------------------

    for index, video_folder in enumerate(video_folders, start=1):

        print(
            f"\nProcessing video {index}/{len(video_folders)}: "
            f"{video_folder.name}"
        )

        try:

            frame_records, statistics = process_video_folder(
                video_folder
            )

            all_frame_records.extend(frame_records)

            video_records.append({
                "Video_ID": video_folder.name,
                "Sentence_Folder": video_folder.parent.name,
                **statistics
            })

            print(
                "Frames:",
                statistics["Processed_Frames"],
                "| Pose:",
                statistics["Pose_Detected_Frames"],
                "| Left hand:",
                statistics["Left_Hand_Detected_Frames"],
                "| Right hand:",
                statistics["Right_Hand_Detected_Frames"]
            )

        except Exception as error:

            print("VIDEO ERROR:", error)

            video_records.append({
                "Video_ID": video_folder.name,
                "Sentence_Folder": video_folder.parent.name,
                "Total_Frames": 0,
                "Processed_Frames": 0,
                "Pose_Detected_Frames": 0,
                "Left_Hand_Detected_Frames": 0,
                "Right_Hand_Detected_Frames": 0,
                "Errors": 1,
                "Status": "FAILED",
                "Error_Details": str(error)
            })

        # Save progress periodically to avoid losing all work.
        if index % 25 == 0:

            pd.DataFrame(video_records).to_csv(
                VIDEO_REPORT,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                f"\nProgress saved: {index}/{len(video_folders)}"
            )

    # --------------------------------------------------------
    # SAVE FRAME LANDMARKS
    # --------------------------------------------------------

    print("\nSaving frame landmark records...")

    frame_df = pd.DataFrame(all_frame_records)

    frame_df.to_csv(
        OUTPUT_ROOT / "isl_cslrt_landmarks.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SAVE VIDEO REPORT
    # --------------------------------------------------------

    video_df = pd.DataFrame(video_records)

    video_df.to_csv(
        VIDEO_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # GENERATE SUMMARY
    # --------------------------------------------------------

    total_videos = len(video_df)

    successful_videos = int(
        (video_df["Status"] == "SUCCESS").sum()
    )

    total_frames = int(
        video_df["Total_Frames"].sum()
    )

    processed_frames = int(
        video_df["Processed_Frames"].sum()
    )

    pose_frames = int(
        video_df["Pose_Detected_Frames"].sum()
    )

    left_frames = int(
        video_df["Left_Hand_Detected_Frames"].sum()
    )

    right_frames = int(
        video_df["Right_Hand_Detected_Frames"].sum()
    )

    error_frames = int(
        video_df["Errors"].sum()
    )

    summary = pd.DataFrame([
        ("Total_Videos", total_videos),
        ("Successful_Videos", successful_videos),
        ("Total_Input_Frames", total_frames),
        ("Processed_Frames", processed_frames),
        ("Pose_Detected_Frames", pose_frames),
        ("Left_Hand_Detected_Frames", left_frames),
        ("Right_Hand_Detected_Frames", right_frames),
        ("Frame_Processing_Errors", error_frames),
        (
            "Pose_Detection_Rate_Percent",
            round(100 * pose_frames / processed_frames, 2)
            if processed_frames else 0
        ),
        (
            "Left_Hand_Detection_Rate_Percent",
            round(100 * left_frames / processed_frames, 2)
            if processed_frames else 0
        ),
        (
            "Right_Hand_Detection_Rate_Percent",
            round(100 * right_frames / processed_frames, 2)
            if processed_frames else 0
        )
    ], columns=["Metric", "Value"])

    summary.to_csv(
        SUMMARY_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MEDIAPIPE EXTRACTION COMPLETED")
    print("=" * 65)

    print("Total videos:", total_videos)
    print("Successful videos:", successful_videos)
    print("Input frames:", total_frames)
    print("Processed frames:", processed_frames)

    print("\nPose detected:", pose_frames)
    print("Left hand detected:", left_frames)
    print("Right hand detected:", right_frames)

    print("Frame errors:", error_frames)

    print("\nLandmark CSV:")
    print(OUTPUT_ROOT / "isl_cslrt_landmarks.csv")

    print("\nVideo report:")
    print(VIDEO_REPORT)

    print("\nSummary report:")
    print(SUMMARY_REPORT)

    print("\nSIGNBRIDGE LANDMARK EXTRACTION FINISHED.")


if __name__ == "__main__":

    main()