

from pathlib import Path
import pandas as pd
import re

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus"
)

CSV_ROOT = DATASET_ROOT / "corpus_csv_files"

GLOSS_FILE = CSV_ROOT / "ISL Corpus sign glosses.csv"

VIDEO_MAPPING_FILE = (
    CSV_ROOT / "ISL_CSLRT_Corpus details.xlsx"
)

ANNOTATION_OUTPUT = (
    PROJECT_ROOT / "datasets" / "annotations"
    / "isl_cslrt_annotations.csv"
)

AUDIT_DIR = PROJECT_ROOT / "results" / "dataset_audit"

UNMAPPED_OUTPUT = AUDIT_DIR / "isl_cslrt_unmapped_videos.csv"
MISSING_OUTPUT = AUDIT_DIR / "isl_cslrt_missing_videos.csv"
DUPLICATE_OUTPUT = AUDIT_DIR / "isl_cslrt_duplicate_glosses.csv"


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

ANNOTATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# NORMALIZE SENTENCES
# ============================================================

def normalize_sentence(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    # Normalize whitespace
    value = re.sub(r"\s+", " ", value)

    # Correct the confirmed dataset formatting variation
    value = re.sub(
        r"\bcollegeschool\b",
        "college school",
        value
    )

    return value


# ============================================================
# RESOLVE VIDEO PATHS
# ============================================================

def resolve_video_path(value):

    if pd.isna(value):
        return None

    raw_path = str(value).strip()

    if raw_path.lower() in {"", "nan", "none", "null", ">>>"}:
        return None

    clean_path = raw_path.replace("\\", "/")

    prefix = "ISL_CSLRT_Corpus/"

    if clean_path.lower().startswith(prefix.lower()):
        clean_path = clean_path[len(prefix):]

    resolved_path = (DATASET_ROOT / clean_path).resolve()

    return resolved_path


# ============================================================
# START PROGRAM
# ============================================================

print("\nISL-CSLRT ANNOTATION PREPARATION")
print("=" * 65)


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

required_paths = [
    DATASET_ROOT,
    GLOSS_FILE,
    VIDEO_MAPPING_FILE
]

for path in required_paths:

    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset path not found:\n{path}"
        )

print("All required dataset paths found.")


# ============================================================
# LOAD GLOSS ANNOTATIONS
# ============================================================

print("\nLoading gloss annotations...")

gloss_df = pd.read_csv(GLOSS_FILE)

required_gloss_columns = ["Sentence", "SIGN GLOSSES"]

for column in required_gloss_columns:

    if column not in gloss_df.columns:
        raise ValueError(
            f"Missing column in gloss CSV: {column}"
        )

gloss_df["Sentence_Key"] = (
    gloss_df["Sentence"].apply(normalize_sentence)
)

# Check duplicate normalized sentence entries
duplicate_glosses = gloss_df[
    gloss_df.duplicated(
        subset=["Sentence_Key"],
        keep=False
    )
].copy()

print(f"Gloss records loaded: {len(gloss_df)}")
print(f"Duplicate sentence entries: {len(duplicate_glosses)}")

# Save duplicate gloss report
duplicate_glosses.to_csv(
    DUPLICATE_OUTPUT,
    index=False
)

# Build gloss lookup
gloss_lookup = {}

for _, row in gloss_df.iterrows():

    sentence_key = row["Sentence_Key"]
    gloss = row["SIGN GLOSSES"]

    if not sentence_key:
        continue

    if sentence_key not in gloss_lookup:
        gloss_lookup[sentence_key] = gloss


# ============================================================
# LOAD EXCEL VIDEO MAPPING
# ============================================================

print("\nLoading Excel video mapping...")

mapping_df = pd.read_excel(VIDEO_MAPPING_FILE)

required_mapping_columns = ["Sentences", "File location"]

for column in required_mapping_columns:

    if column not in mapping_df.columns:
        raise ValueError(
            f"Missing column in Excel mapping: {column}"
        )

print(f"Excel mapping records: {len(mapping_df)}")


# ============================================================
# PREPARE VIDEO ANNOTATIONS
# ============================================================

print("\nPreparing video annotations...")

prepared_records = []
missing_records = []

for index, row in mapping_df.iterrows():

    original_sentence = row["Sentences"]
    original_path = row["File location"]

    sentence_key = normalize_sentence(original_sentence)

    video_path = resolve_video_path(original_path)

    if video_path is None:

        missing_records.append({
            "Excel_Row": index + 2,
            "English_Sentence": original_sentence,
            "Original_Video_Path": original_path,
            "Issue": "MISSING_OR_MALFORMED_PATH"
        })

        continue

    if not video_path.is_file():

        missing_records.append({
            "Excel_Row": index + 2,
            "English_Sentence": original_sentence,
            "Original_Video_Path": original_path,
            "Resolved_Video_Path": str(video_path),
            "Issue": "VIDEO_FILE_NOT_FOUND"
        })

        continue

    # Find corresponding gloss
    gloss = gloss_lookup.get(sentence_key)

    if pd.isna(gloss) if gloss is not None else True:
        gloss = None

    if gloss is not None:
        gloss = str(gloss).strip()

        if not gloss or gloss.lower() in {"nan", "none", "null"}:
            gloss = None

    if gloss is None:

        annotation_status = "MISSING_GLOSS"

    else:

        annotation_status = "VALID"

    prepared_records.append({

        "Video_Path": str(video_path),

        "Relative_Video_Path": str(
            video_path.relative_to(PROJECT_ROOT)
        ),

        "English_Sentence": original_sentence,

        "Sign_Gloss": gloss,

        "Sentence_Key": sentence_key,

        "Annotation_Status": annotation_status

    })


# ============================================================
# CREATE ANNOTATION DATAFRAME
# ============================================================

annotations_df = pd.DataFrame(prepared_records)


# ============================================================
# CHECK DUPLICATE VIDEO PATHS
# ============================================================

if not annotations_df.empty:

    duplicate_video_paths = annotations_df[
        annotations_df.duplicated(
            subset=["Video_Path"],
            keep=False
        )
    ].copy()

else:

    duplicate_video_paths = pd.DataFrame()


# ============================================================
# SCAN ALL ACTUAL VIDEO FILES
# ============================================================

print("\nScanning sentence-level video folders...")

video_extensions = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv"
}

actual_videos = []

video_root = DATASET_ROOT / "Videos_Sentence_Level"

if video_root.exists():

    for file_path in video_root.rglob("*"):

        if file_path.is_file() and file_path.suffix.lower() in video_extensions:

            actual_videos.append(file_path.resolve())


mapped_paths = set()

if not annotations_df.empty:

    mapped_paths = {
        Path(path).resolve()
        for path in annotations_df["Video_Path"]
    }


unmapped_videos = [
    path for path in actual_videos
    if path not in mapped_paths
]

unmapped_df = pd.DataFrame({

    "Video_Path": [str(path) for path in unmapped_videos],

    "Relative_Video_Path": [
        str(path.relative_to(PROJECT_ROOT))
        for path in unmapped_videos
    ]

})


# ============================================================
# SAVE OUTPUT FILES
# ============================================================

annotations_df.to_csv(
    ANNOTATION_OUTPUT,
    index=False
)

pd.DataFrame(missing_records).to_csv(
    MISSING_OUTPUT,
    index=False
)

unmapped_df.to_csv(
    UNMAPPED_OUTPUT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 65)
print("ISL-CSLRT ANNOTATION PREPARATION SUMMARY")
print("=" * 65)

print(f"Gloss records: {len(gloss_df)}")
print(f"Excel mapping records: {len(mapping_df)}")

print(f"Prepared video annotations: {len(annotations_df)}")

if not annotations_df.empty:

    status_counts = annotations_df[
        "Annotation_Status"
    ].value_counts()

    print(
        f"Valid annotations: "
        f"{status_counts.get('VALID', 0)}"
    )

    print(
        f"Missing gloss annotations: "
        f"{status_counts.get('MISSING_GLOSS', 0)}"
    )

else:

    print("Valid annotations: 0")
    print("Missing gloss annotations: 0")


print(
    f"Duplicate gloss sentences: "
    f"{len(duplicate_glosses)}"
)

print(
    f"Duplicate video paths: "
    f"{len(duplicate_video_paths)}"
)

print(
    f"Missing/malformed video paths: "
    f"{len(missing_records)}"
)

print(
    f"Additional unmapped videos: "
    f"{len(unmapped_videos)}"
)

print(f"Total actual videos: {len(actual_videos)}")


if not annotations_df.empty:

    print("\nANNOTATION STATUS")
    print("-" * 65)

    print(
        annotations_df["Annotation_Status"].value_counts()
    )


# ============================================================
# OUTPUT FILE LOCATIONS
# ============================================================

print("\nOUTPUT FILES")
print("-" * 65)

print(f"Annotations: {ANNOTATION_OUTPUT}")
print(f"Unmapped videos: {UNMAPPED_OUTPUT}")
print(f"Missing videos: {MISSING_OUTPUT}")
print(f"Duplicate glosses: {DUPLICATE_OUTPUT}")


print("\n" + "=" * 65)
print("ANNOTATION PREPARATION COMPLETED")
print("=" * 65)
