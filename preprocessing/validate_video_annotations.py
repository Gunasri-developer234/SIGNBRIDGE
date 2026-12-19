from pathlib import Path
import pandas as pd

ROOT = Path("datasets/raw/ISL_CSLRT_Corpus")
VIDEO_ROOT = ROOT / "Videos_Sentence_Level"

EXCEL_FILE = (
    ROOT / "corpus_csv_files"
    / "ISL_CSLRT_Corpus details.xlsx"
)

OUTPUT = Path("results/dataset_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)


def normalize_path(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value in ["", ">>>"]:
        return ""

    value = value.replace("\\", "/").lower()

    # Remove the dataset root prefix if present.
    prefix = "isl_cslrt_corpus/"

    if value.startswith(prefix):
        value = value[len(prefix):]

    return value


# Read Excel mapping
df = pd.read_excel(EXCEL_FILE)

df["Normalized_Path"] = df["File location"].apply(
    normalize_path
)

df = df[df["Normalized_Path"] != ""].copy()


# Collect actual videos
actual_videos = []

for video in VIDEO_ROOT.rglob("*"):

    if video.is_file() and video.suffix.lower() in [
        ".mp4", ".mov", ".avi"
    ]:

        relative_path = video.relative_to(ROOT)

        actual_videos.append({
            "Normalized_Path": normalize_path(
                relative_path.as_posix()
            ),
            "Filename": video.name,
            "Actual_Path": str(video)
        })


actual_df = pd.DataFrame(actual_videos)

actual_paths = set(actual_df["Normalized_Path"])


# Validate mappings
df["Exists"] = df["Normalized_Path"].isin(actual_paths)

df["Status"] = df["Exists"].map({
    True: "VALID",
    False: "NOT_FOUND"
})

df["Duplicate"] = df.duplicated(
    subset=["Normalized_Path"],
    keep=False
)


# Identify unmapped videos
mapped_paths = set(df["Normalized_Path"])

unmapped_df = actual_df[
    ~actual_df["Normalized_Path"].isin(mapped_paths)
].copy()


# Save reports
df.to_csv(
    OUTPUT / "validated_video_annotations.csv",
    index=False
)

unmapped_df.to_csv(
    OUTPUT / "unmapped_videos.csv",
    index=False
)


# Summary
print("\nISL-CSLRT ANNOTATION VALIDATION")
print("=" * 55)

print("Excel valid mapping rows:", len(df))
print("Unique mapped paths:", df["Normalized_Path"].nunique())
print("Valid mapped videos:", int(df["Exists"].sum()))
print("Missing mapped videos:", int((~df["Exists"]).sum()))
print("Duplicate mapping rows:", int(df["Duplicate"].sum()))

print("Actual videos:", len(actual_df))
print("Unmapped additional videos:", len(unmapped_df))

print("\nSentence categories:", df["Sentences"].nunique())

print("\nValidation status:")
print(df["Status"].value_counts())

print("\nReports saved in:", OUTPUT.resolve())