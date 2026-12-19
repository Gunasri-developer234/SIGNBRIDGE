import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LANDMARK_FILE = (
    ROOT / "datasets" / "processed" /
    "isl_cslrt_landmarks" / "isl_cslrt_landmarks.csv"
)

OUTPUT_DIR = ROOT / "results" / "diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 60)
print("SIGNBRIDGE - HAND LANDMARK QUALITY ANALYSIS")
print("=" * 60)

df = pd.read_csv(LANDMARK_FILE)

print("\nTotal landmark frames:", len(df))

required = [
    "Video_ID",
    "Left_Hand_Detected",
    "Right_Hand_Detected"
]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Detection statistics
left_rate = df["Left_Hand_Detected"].astype(bool).mean()
right_rate = df["Right_Hand_Detected"].astype(bool).mean()

print("\nHAND DETECTION RATES")
print("Left hand:", round(left_rate * 100, 2), "%")
print("Right hand:", round(right_rate * 100, 2), "%")

# Per-video detection rates
video_stats = df.groupby("Video_ID").agg(
    Total_Frames=("Video_ID", "size"),
    Left_Detected=("Left_Hand_Detected", "sum"),
    Right_Detected=("Right_Hand_Detected", "sum")
).reset_index()

video_stats["Left_Detection_Rate"] = (
    video_stats["Left_Detected"] /
    video_stats["Total_Frames"]
)

video_stats["Right_Detection_Rate"] = (
    video_stats["Right_Detected"] /
    video_stats["Total_Frames"]
)

video_stats["Both_Hands_Rate"] = (
    df.assign(
        Both_Detected=(
            df["Left_Hand_Detected"].astype(bool) &
            df["Right_Hand_Detected"].astype(bool)
        )
    )
    .groupby("Video_ID")["Both_Detected"]
    .mean()
    .values
)

# Categorise videos by hand detection quality
video_stats["Detection_Category"] = np.select(
    [
        video_stats["Both_Hands_Rate"] >= 0.70,
        video_stats["Both_Hands_Rate"] >= 0.30,
        video_stats["Both_Hands_Rate"] > 0
    ],
    [
        "GOOD",
        "MODERATE",
        "LOW"
    ],
    default="NO_BOTH_HANDS"
)

print("\nVIDEO-LEVEL HAND QUALITY")
print(
    video_stats["Detection_Category"]
    .value_counts()
    .to_string()
)

# Save detailed results
video_stats.to_csv(
    OUTPUT_DIR / "hand_detection_video_quality.csv",
    index=False
)

print("\nVideos with lowest hand detection:")
print(
    video_stats.sort_values(
        "Both_Hands_Rate"
    ).head(15).to_string(index=False)
)

print("\nVideos with highest hand detection:")
print(
    video_stats.sort_values(
        "Both_Hands_Rate",
        ascending=False
    ).head(15).to_string(index=False)
)

print("\nReport saved:")
print(OUTPUT_DIR / "hand_detection_video_quality.csv")

print("\n" + "=" * 60)
print("HAND LANDMARK ANALYSIS COMPLETED")
print("=" * 60)