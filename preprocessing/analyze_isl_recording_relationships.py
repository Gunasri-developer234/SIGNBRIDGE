
from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS = (
    ROOT / "datasets" / "annotations"
    / "isl_cslrt_annotations.csv"
)

UNMAPPED = (
    ROOT / "results" / "dataset_audit"
    / "isl_cslrt_unmapped_videos.csv"
)

OUTPUT = ROOT / "results" / "dataset_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# VIDEO FINGERPRINTING
# ============================================================

def get_video_fingerprint(video_path):
    """
    Extract three grayscale frame fingerprints.
    No images are saved to disk.
    """

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return None

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if frame_count <= 0:
        capture.release()
        return None

    fingerprints = []

    for fraction in (0.20, 0.50, 0.80):

        frame_number = min(
            int(frame_count * fraction),
            frame_count - 1
        )

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = capture.read()

        if not success:
            fingerprints.append(None)
            continue

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Resize to standard dimensions.
        gray = cv2.resize(
            gray,
            (32, 32)
        )

        # Normalize brightness.
        gray = cv2.equalizeHist(gray)

        fingerprints.append(gray)

    capture.release()

    return fingerprints


def fingerprint_similarity(fp1, fp2):
    """
    Compare corresponding sampled frames.
    Uses normalized pixel correlation.
    """

    if fp1 is None or fp2 is None:
        return None

    scores = []

    for image1, image2 in zip(fp1, fp2):

        if image1 is None or image2 is None:
            continue

        a = image1.astype(np.float32).flatten()
        b = image2.astype(np.float32).flatten()

        a -= a.mean()
        b -= b.mean()

        denominator = (
            np.linalg.norm(a) *
            np.linalg.norm(b)
        )

        if denominator == 0:
            continue

        correlation = float(
            np.dot(a, b) / denominator
        )

        scores.append(correlation)

    if not scores:
        return None

    return float(np.mean(scores))


# ============================================================
# FILENAME COMPARISON
# ============================================================

def normalized_filename(filename):

    stem = Path(filename).stem.lower()

    stem = re.sub(r"\(\d+\)", "", stem)
    stem = re.sub(r"[_\-\s]+", "", stem)
    stem = re.sub(r"\d+$", "", stem)

    return stem


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading annotation records...")

mapped_df = pd.read_csv(ANNOTATIONS)
unmapped_df = pd.read_csv(UNMAPPED)

records = []

for _, row in mapped_df.iterrows():

    path = Path(row["Video_Path"])

    records.append({
        "Video_Path": str(path),
        "Filename": path.name,
        "Sentence_Folder": path.parent.name,
        "Group": "MAPPED",
        "Normalized_Filename": normalized_filename(path.name)
    })


for _, row in unmapped_df.iterrows():

    path = Path(row["Video_Path"])

    records.append({
        "Video_Path": str(path),
        "Filename": path.name,
        "Sentence_Folder": path.parent.name,
        "Group": "UNMAPPED",
        "Normalized_Filename": normalized_filename(path.name)
    })


inventory = pd.DataFrame(records)

print("Mapped videos:", (inventory["Group"] == "MAPPED").sum())
print("Unmapped videos:", (inventory["Group"] == "UNMAPPED").sum())


# ============================================================
# STEP 1: FILENAME RELATIONSHIPS
# ============================================================

print("\nAnalysing filenames...")

filename_results = []

for folder, group in inventory.groupby("Sentence_Folder"):

    mapped = group[group["Group"] == "MAPPED"]
    unmapped = group[group["Group"] == "UNMAPPED"]

    for _, unmapped_row in unmapped.iterrows():

        matches = mapped[
            mapped["Normalized_Filename"]
            == unmapped_row["Normalized_Filename"]
        ]

        filename_results.append({

            "Sentence_Folder": folder,

            "Unmapped_Filename":
                unmapped_row["Filename"],

            "Matching_Mapped_Filenames":
                " | ".join(matches["Filename"].tolist()),

            "Filename_Match_Count":
                len(matches),

            "Filename_Match_Found":
                len(matches) > 0
        })


filename_df = pd.DataFrame(filename_results)

filename_file = (
    OUTPUT / "isl_filename_relationships.csv"
)

filename_df.to_csv(filename_file, index=False)

print(
    "Filename matches:",
    filename_df["Filename_Match_Found"].sum()
    if not filename_df.empty else 0
)


# ============================================================
# STEP 2: EXTRACT VIDEO FINGERPRINTS
# ============================================================

print("\nExtracting video fingerprints...")

fingerprints = {}

for index, row in inventory.iterrows():

    path = Path(row["Video_Path"])

    fingerprints[str(path)] = (
        get_video_fingerprint(path)
    )

    if (index + 1) % 50 == 0:
        print(
            f"Processed {index + 1}/{len(inventory)} videos"
        )


# ============================================================
# STEP 3: COMPARE EACH UNMAPPED VIDEO WITH MAPPED
# VIDEOS IN THE SAME SENTENCE FOLDER
# ============================================================

print("\nComparing visual similarity...")

similarity_results = []

for folder, group in inventory.groupby("Sentence_Folder"):

    mapped = group[group["Group"] == "MAPPED"]
    unmapped = group[group["Group"] == "UNMAPPED"]

    for _, unknown in unmapped.iterrows():

        unknown_path = unknown["Video_Path"]
        unknown_fp = fingerprints.get(unknown_path)

        best_score = None
        best_match = None

        for _, known in mapped.iterrows():

            known_path = known["Video_Path"]

            score = fingerprint_similarity(
                unknown_fp,
                fingerprints.get(known_path)
            )

            if score is None:
                continue

            if best_score is None or score > best_score:

                best_score = score
                best_match = known["Filename"]

        similarity_results.append({

            "Sentence_Folder": folder,

            "Unmapped_Filename":
                unknown["Filename"],

            "Best_Matching_Mapped_Filename":
                best_match,

            "Best_Visual_Similarity":
                round(best_score, 4)
                if best_score is not None
                else None
        })


similarity_df = pd.DataFrame(similarity_results)

similarity_file = (
    OUTPUT / "isl_visual_similarity_candidates.csv"
)

similarity_df.to_csv(
    similarity_file,
    index=False
)


# ============================================================
# STEP 4: SUMMARIZE SIMILARITY
# ============================================================

print("\nVisual similarity summary:")

if not similarity_df.empty:

    similarity_df["Similarity_Category"] = pd.cut(
        similarity_df["Best_Visual_Similarity"],
        bins=[-1, 0.50, 0.75, 0.90, 1.01],
        labels=[
            "LOW",
            "MODERATE",
            "HIGH",
            "VERY_HIGH"
        ]
    )

    print(
        similarity_df[
            "Similarity_Category"
        ].value_counts(dropna=False).to_string()
    )

    similarity_df.to_csv(
        similarity_file,
        index=False
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ISL RECORDING RELATIONSHIP ANALYSIS COMPLETED")
print("=" * 60)

print("\nFilename report:")
print(filename_file)

print("\nVisual similarity report:")
print(similarity_file)

print("\nTotal unmapped videos analysed:", len(unmapped_df))

print("\nIMPORTANT:")
print(
    "Visual similarity is only a candidate indicator. "
    "It does not prove duplicate recordings, identical signs, "
    "or signer identity."
)
