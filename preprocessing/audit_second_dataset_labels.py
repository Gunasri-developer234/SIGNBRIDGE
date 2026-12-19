from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path("datasets/raw/sign project")

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}

records = []

for folder in sorted(ROOT.iterdir()):

    if not folder.is_dir():
        continue

    videos = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    ]

    records.append({
        "Sign_Label": folder.name,
        "Video_Count": len(videos),
        "Video_Filenames": " | ".join(
            file.name for file in videos
        )
    })

df = pd.DataFrame(records)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "second_dataset_label_audit.csv"
df.to_csv(report, index=False)

print("\nSECOND DATASET LABEL AUDIT")
print("=" * 60)

print("Total sign categories:", len(df))
print("Total videos:", df["Video_Count"].sum())

print("\nVideos per category:")
print(df[["Sign_Label", "Video_Count"]].to_string(index=False))

print("\nCategory statistics:")
print(df["Video_Count"].describe())

print("\nCategories with fewer than 5 videos:")
print(
    df[df["Video_Count"] < 5][
        ["Sign_Label", "Video_Count"]
    ].to_string(index=False)
)

print("\nReport saved to:", report)