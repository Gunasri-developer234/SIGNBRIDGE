from pathlib import Path
import pandas as pd
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus"
)

EXCEL_FILE = (
    DATASET_ROOT
    / "corpus_csv_files"
    / "ISL_CSLRT_Corpus details.xlsx"
)

print("\nSIGNBRIDGE - DATASET STRUCTURE INSPECTION")
print("=" * 65)

# 1. Display main directories
print("\n1. MAIN DATASET DIRECTORIES")
print("-" * 65)

for item in sorted(DATASET_ROOT.iterdir()):
    if item.is_dir():
        print(f"[FOLDER] {item.name}")
    else:
        print(f"[FILE]   {item.name}")

# 2. Inspect sentence-level video mappings
print("\n2. SENTENCE VIDEO MAPPING")
print("-" * 65)

df = pd.read_excel(EXCEL_FILE, sheet_name="Sheet1")

print("Excel video entries:", len(df))
print("Unique sentences:", df["Sentences"].nunique())

# Check whether mapped videos actually exist
valid = 0
missing = []

for relative_path in df["File location"].dropna():
    full_path = DATASET_ROOT.parent / Path(relative_path)

    if full_path.exists():
        valid += 1
    else:
        missing.append(str(relative_path))

print("Existing mapped videos:", valid)
print("Missing mapped videos:", len(missing))

if missing:
    print("\nFirst 10 missing paths:")
    for path in missing[:10]:
        print(path)

# 3. Count actual video files
print("\n3. ACTUAL VIDEO FILES")
print("-" * 65)

video_extensions = {".mp4", ".mov", ".avi", ".mkv"}

videos = [
    p for p in DATASET_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in video_extensions
]

print("Total actual videos:", len(videos))

# 4. Inspect folder distribution
print("\n4. VIDEO FOLDER DISTRIBUTION")
print("-" * 65)

folder_counts = Counter(
    p.parent.relative_to(DATASET_ROOT).parts[0]
    if p.parent != DATASET_ROOT else "ROOT"
    for p in videos
)

for folder, count in folder_counts.most_common():
    print(f"{folder}: {count} videos")

# 5. Inspect numeric folders in sentence-level frames
print("\n5. POSSIBLE SIGNER/VARIANT FOLDERS")
print("-" * 65)

frame_root = DATASET_ROOT / "Frames_Sentence_Level"

if frame_root.exists():
    numeric_folders = Counter()

    for image in frame_root.rglob("*"):
        if image.is_file() and image.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            relative_parts = image.relative_to(frame_root).parts

            if len(relative_parts) >= 2:
                numeric_folders[relative_parts[1]] += 1

    for folder, count in sorted(numeric_folders.items()):
        print(f"Folder {folder}: {count} frames")
else:
    print("Sentence-level frame directory not found.")

print("\nINSPECTION COMPLETED")