from pathlib import Path
from collections import Counter

ROOT = Path("datasets/raw/sign project")

video_extensions = {".mp4", ".mov", ".avi"}
metadata_extensions = {
    ".csv", ".xlsx", ".xls", ".json",
    ".txt", ".tsv", ".xml"
}

videos = []
metadata = []
other_files = []

for file in ROOT.rglob("*"):

    if not file.is_file():
        continue

    suffix = file.suffix.lower()

    if suffix in video_extensions:
        videos.append(file)

    elif suffix in metadata_extensions:
        metadata.append(file)

    else:
        other_files.append(file)


print("\nSECOND DATASET INSPECTION")
print("=" * 60)

print("Total videos:", len(videos))
print("Metadata files:", len(metadata))
print("Other files:", len(other_files))

print("\nVIDEO FORMATS")
print(Counter(v.suffix.lower() for v in videos))

print("\nMETADATA FILES")
for file in metadata:
    print(file.relative_to(ROOT))

print("\nTOP-LEVEL FOLDERS")
for folder in sorted(ROOT.iterdir()):
    if folder.is_dir():
        print(folder.name)

print("\nSAMPLE VIDEO FILENAMES")
for video in videos[:30]:
    print(video.relative_to(ROOT))

print("\nINSPECTION COMPLETED")