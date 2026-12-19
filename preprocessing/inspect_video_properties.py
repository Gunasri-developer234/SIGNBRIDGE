from pathlib import Path
import cv2
import pandas as pd

ROOT = Path("datasets/raw/ISL_CSLRT_Corpus")
VIDEO_ROOT = ROOT / "Videos_Sentence_Level"

results = []

for sentence_folder in sorted(VIDEO_ROOT.iterdir()):

    if not sentence_folder.is_dir():
        continue

    sentence = sentence_folder.name

    for video_path in sorted(sentence_folder.iterdir()):

        if video_path.suffix.lower() not in [".mp4", ".mov", ".avi"]:
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("Cannot open:", video_path)
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = frame_count / fps if fps > 0 else 0

        results.append({
            "Sentence": sentence,
            "Video": video_path.name,
            "Width": width,
            "Height": height,
            "FPS": round(fps, 2),
            "Frame_Count": frame_count,
            "Duration_Seconds": round(duration, 2)
        })

        cap.release()

df = pd.DataFrame(results)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "video_properties_report.csv"
df.to_csv(report, index=False)

print("\nVIDEO PROPERTY SUMMARY")
print("-" * 60)

print("Total videos:", len(df))

if not df.empty:
    print("\nVideo resolution distribution:")
    print(df.groupby(["Width", "Height"]).size())

    print("\nFPS distribution:")
    print(df["FPS"].value_counts().head(10))

    print("\nSample video details:")
    print(df.head(20).to_string(index=False))

print("\nReport saved to:", report)