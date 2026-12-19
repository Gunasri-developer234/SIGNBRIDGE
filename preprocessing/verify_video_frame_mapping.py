from pathlib import Path
import pandas as pd
import re

ROOT = Path("datasets/raw/ISL_CSLRT_Corpus")

VIDEO_ROOT = ROOT / "Videos_Sentence_Level"
FRAME_ROOT = ROOT / "Frames_Sentence_Level"

results = []

for sentence_folder in sorted(VIDEO_ROOT.iterdir()):

    if not sentence_folder.is_dir():
        continue

    sentence = sentence_folder.name

    videos = [
        f for f in sentence_folder.iterdir()
        if f.suffix.lower() in [".mp4", ".mov", ".avi"]
    ]

    frame_sentence_folder = FRAME_ROOT / sentence

    frame_variants = {}

    if frame_sentence_folder.exists():
        for variant_folder in frame_sentence_folder.iterdir():

            if variant_folder.is_dir():
                images = [
                    f for f in variant_folder.iterdir()
                    if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
                ]

                frame_variants[variant_folder.name] = len(images)

    results.append({
        "Sentence": sentence,
        "Video_Count": len(videos),
        "Frame_Variants": len(frame_variants),
        "Frame_Counts": str(frame_variants),
        "Video_Filenames": " | ".join(f.name for f in videos)
    })

df = pd.DataFrame(results)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

file_path = output / "video_frame_mapping_report.csv"
df.to_csv(file_path, index=False)

print("\nVIDEO AND FRAME MAPPING REPORT")
print("-" * 65)

print(df[[
    "Sentence",
    "Video_Count",
    "Frame_Variants"
]].to_string(index=False))

print("\nTotal videos:", df["Video_Count"].sum())
print("Total sentences:", len(df))
print("\nReport saved to:", file_path)