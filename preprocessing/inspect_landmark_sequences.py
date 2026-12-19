import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_landmarks"
    / "isl_cslrt_landmarks.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\nSIGNBRIDGE - LANDMARK SEQUENCE INSPECTION")
    print("=" * 50)

    if not INPUT_FILE.exists():
        print(f"ERROR: File not found:\n{INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print("\n1. DATASET OVERVIEW")
    print("-" * 40)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\n2. COLUMN NAMES")
    print("-" * 40)

    for column in df.columns:
        print(column)

    print("\n3. VIDEO AND FRAME INFORMATION")
    print("-" * 40)

    possible_video_columns = [
        c for c in df.columns
        if "video" in c.lower() or "path" in c.lower()
    ]

    possible_frame_columns = [
        c for c in df.columns
        if "frame" in c.lower() or "index" in c.lower()
    ]

    print("Video-related columns:", possible_video_columns)
    print("Frame-related columns:", possible_frame_columns)

    for column in possible_video_columns:
        print(f"Unique values in {column}:", df[column].nunique())

    for column in possible_frame_columns:
        print(f"\nSample values in {column}:")
        print(df[column].head(10).to_list())

    print("\n4. LANDMARK GROUPS")
    print("-" * 40)

    groups = {
        "Pose": [c for c in df.columns if c.startswith("pose_")],
        "Left Hand": [
            c for c in df.columns if c.startswith("left_hand_")
        ],
        "Right Hand": [
            c for c in df.columns if c.startswith("right_hand_")
        ],
    }

    for group, columns in groups.items():
        print(f"{group}: {len(columns)} columns")

        if columns:
            missing = df[columns].isna().sum().sum()
            total = len(df) * len(columns)
            percentage = (missing / total) * 100

            print(f"  Missing values: {missing}")
            print(f"  Missing percentage: {percentage:.2f}%")

    print("\n5. DETECTION FLAGS")
    print("-" * 40)

    detection_columns = [
        c for c in df.columns
        if "detected" in c.lower()
    ]

    for column in detection_columns:
        print(f"\n{column}")
        print(df[column].value_counts(dropna=False))

    print("\n6. FRAME COUNTS PER VIDEO")
    print("-" * 40)

    if possible_video_columns:
        video_column = possible_video_columns[0]

        frame_counts = (
            df.groupby(video_column)
            .size()
            .reset_index(name="Frame_Count")
        )

        print(frame_counts["Frame_Count"].describe())

        output_file = (
            OUTPUT_DIR / "isl_landmark_sequence_lengths.csv"
        )

        frame_counts.to_csv(output_file, index=False)
        print("\nFrame-count report saved:", output_file)

    print("\nINSPECTION COMPLETED.")


if __name__ == "__main__":
    main()