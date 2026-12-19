from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus"

VIDEO_ROOT = DATASET / "Videos_Sentence_Level"
FRAME_ROOT = DATASET / "Frames_Sentence_Level"

print("\nSIGNBRIDGE - SIGNER VARIANT INVESTIGATION")
print("=" * 65)

# 1. Inspect video folder structure
print("\n1. VIDEO DIRECTORY STRUCTURE")
print("-" * 65)

for sentence_folder in sorted(VIDEO_ROOT.iterdir()):
    if sentence_folder.is_dir():
        videos = [
            p for p in sentence_folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {
                ".mp4", ".mov", ".avi", ".mkv"
            }
        ]

        print(
            f"{sentence_folder.name}: "
            f"{len(videos)} videos"
        )

# 2. Inspect frame folder structure
print("\n2. FRAME DIRECTORY STRUCTURE")
print("-" * 65)

for sentence_folder in sorted(FRAME_ROOT.iterdir()):
    if not sentence_folder.is_dir():
        continue

    print(f"\nSentence: {sentence_folder.name}")

    for variant_folder in sorted(sentence_folder.iterdir()):
        if variant_folder.is_dir():
            images = [
                p for p in variant_folder.rglob("*")
                if p.is_file() and p.suffix.lower() in {
                    ".jpg", ".jpeg", ".png"
                }
            ]

            print(
                f"  Folder {variant_folder.name}: "
                f"{len(images)} frames"
            )

# 3. Count numbered folders
print("\n3. NUMBERED FOLDER SUMMARY")
print("-" * 65)

variant_counts = Counter()

for image in FRAME_ROOT.rglob("*"):
    if image.is_file() and image.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:
        relative = image.relative_to(FRAME_ROOT)

        if len(relative.parts) >= 3:
            variant_counts[relative.parts[1]] += 1

for variant, count in sorted(variant_counts.items()):
    print(f"Variant {variant}: {count} frames")

# 4. Show examples of actual video paths
print("\n4. SAMPLE VIDEO PATHS")
print("-" * 65)

all_videos = sorted(
    p for p in VIDEO_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in {
        ".mp4", ".mov", ".avi", ".mkv"
    }
)

for video in all_videos[:20]:
    print(video.relative_to(DATASET))

print("\nINSPECTION COMPLETED")