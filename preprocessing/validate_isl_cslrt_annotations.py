
from pathlib import Path
import pandas as pd

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    PROJECT_ROOT / "datasets" / "annotations"
    / "isl_cslrt_annotations.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_REPORT = OUTPUT_DIR / "isl_cslrt_validation_report.csv"
INVALID_REPORT = OUTPUT_DIR / "isl_cslrt_invalid_annotations.csv"
DUPLICATE_REPORT = OUTPUT_DIR / "isl_cslrt_duplicate_annotations.csv"


# ============================================================
# START VALIDATION
# ============================================================

print("\nISL-CSLRT ANNOTATION VALIDATION")
print("=" * 65)

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(
        f"Annotation file not found: {ANNOTATION_FILE}"
    )

df = pd.read_csv(ANNOTATION_FILE)

print(f"Records loaded: {len(df)}")
print("Available columns:", list(df.columns))


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Video_Path",
    "English_Sentence",
    "Sign_Gloss",
    "Annotation_Status"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# ============================================================
# VALIDATE RECORDS
# ============================================================

valid_records = []
invalid_records = []
duplicate_records = []

seen_paths = set()

for _, row in df.iterrows():

    issues = []

    video_path_value = row["Video_Path"]
    sentence_value = row["English_Sentence"]
    gloss_value = row["Sign_Gloss"]

    resolved_path = None

    # Check video path
    if pd.isna(video_path_value) or not str(video_path_value).strip():
        issues.append("MISSING_VIDEO_PATH")
    else:
        resolved_path = Path(str(video_path_value).strip())

        if not resolved_path.is_absolute():
            resolved_path = (PROJECT_ROOT / resolved_path).resolve()

        if not resolved_path.is_file():
            issues.append("VIDEO_FILE_NOT_FOUND")

    # Check English sentence
    if pd.isna(sentence_value) or not str(sentence_value).strip():
        issues.append("MISSING_ENGLISH_SENTENCE")

    # Check sign gloss
    if pd.isna(gloss_value) or not str(gloss_value).strip():
        issues.append("MISSING_SIGN_GLOSS")

    # Check duplicate video paths
    if resolved_path is not None:
        normalized_path = str(resolved_path).lower()

        if normalized_path in seen_paths:
            issues.append("DUPLICATE_VIDEO_PATH")
            duplicate_records.append(row.to_dict())
        else:
            seen_paths.add(normalized_path)

    record = row.to_dict()
    record["Validation_Issues"] = "; ".join(issues)

    if issues:
        invalid_records.append(record)
    else:
        valid_records.append(record)


# ============================================================
# CREATE REPORTS
# ============================================================

valid_df = pd.DataFrame(valid_records)
invalid_df = pd.DataFrame(invalid_records)
duplicate_df = pd.DataFrame(duplicate_records)

valid_df.to_csv(VALID_REPORT, index=False)
invalid_df.to_csv(INVALID_REPORT, index=False)
duplicate_df.to_csv(DUPLICATE_REPORT, index=False)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ISL-CSLRT VALIDATION SUMMARY")
print("=" * 65)

print(f"Total annotation records: {len(df)}")
print(f"Valid records: {len(valid_df)}")
print(f"Invalid records: {len(invalid_df)}")
print(f"Duplicate video paths: {len(duplicate_df)}")

print("\nOriginal annotation status:")
print(df["Annotation_Status"].value_counts(dropna=False))

print("\nValidation issue breakdown:")

if len(invalid_df) > 0:
    issue_counts = (
        invalid_df["Validation_Issues"]
        .str.split("; ")
        .explode()
        .value_counts()
    )
    print(issue_counts.to_string())
else:
    print("No validation issues found.")

print("\nOUTPUT FILES")
print("-" * 65)
print(f"Valid report: {VALID_REPORT}")
print(f"Invalid report: {INVALID_REPORT}")
print(f"Duplicate report: {DUPLICATE_REPORT}")

print("\n" + "=" * 65)

if len(invalid_df) == 0 and len(duplicate_df) == 0:
    print("VALIDATION PASSED")
else:
    print("VALIDATION COMPLETED WITH ISSUES")

print("=" * 65)
