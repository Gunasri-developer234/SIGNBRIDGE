
from pathlib import Path
import pandas as pd
import re

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INVALID_FILE = (
    PROJECT_ROOT / "results" / "dataset_audit"
    / "isl_cslrt_invalid_annotations.csv"
)

ORIGINAL_GLOSS_FILE = (
    PROJECT_ROOT / "datasets" / "raw"
    / "ISL_CSLRT_Corpus" / "corpus_csv_files"
    / "ISL Corpus sign glosses.csv"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_sentence(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s]", "", value)

    return value


# ============================================================
# LOAD FILES
# ============================================================

print("\nISL-CSLRT MISSING GLOSS INVESTIGATION")
print("=" * 70)

if not INVALID_FILE.exists():
    raise FileNotFoundError(f"Invalid file not found: {INVALID_FILE}")

if not ORIGINAL_GLOSS_FILE.exists():
    raise FileNotFoundError(
        f"Original gloss file not found: {ORIGINAL_GLOSS_FILE}"
    )

invalid_df = pd.read_csv(INVALID_FILE)
gloss_df = pd.read_csv(ORIGINAL_GLOSS_FILE)

print(f"Missing-gloss records: {len(invalid_df)}")
print(f"Original gloss records: {len(gloss_df)}")

# Identify original CSV columns
print("\nOriginal gloss CSV columns:")
print(list(gloss_df.columns))

if "Sentence" not in gloss_df.columns:
    raise ValueError("Sentence column not found in original gloss CSV.")

if "SIGN GLOSSES" not in gloss_df.columns:
    raise ValueError("SIGN GLOSSES column not found in original gloss CSV.")

# Create normalized matching keys
gloss_df["Normalized_Sentence"] = (
    gloss_df["Sentence"].apply(normalize_sentence)
)

invalid_df["Normalized_Sentence"] = (
    invalid_df["English_Sentence"].apply(normalize_sentence)
)


# ============================================================
# INVESTIGATE EACH MISSING RECORD
# ============================================================

for index, row in invalid_df.iterrows():

    sentence = row["English_Sentence"]
    key = row["Normalized_Sentence"]

    matches = gloss_df[
        gloss_df["Normalized_Sentence"] == key
    ]

    print("\n" + "-" * 70)
    print(f"RECORD {index + 1}")
    print("-" * 70)

    print(f"English sentence : {sentence}")
    print(f"Sentence key     : {row.get('Sentence_Key', 'N/A')}")
    print(f"Video path       : {row.get('Video_Path', 'N/A')}")
    print(f"Annotation status: {row.get('Annotation_Status', 'N/A')}")

    if len(matches) == 0:
        print("\nRESULT: No exact sentence match in original gloss CSV.")

    elif len(matches) == 1:
        print("\nRESULT: Matching sentence found.")
        print(f"Original sentence: {matches.iloc[0]['Sentence']}")
        print(f"Original gloss   : {matches.iloc[0]['SIGN GLOSSES']}")

    else:
        print("\nRESULT: Multiple matching sentences found.")

        for _, match in matches.iterrows():
            print(f"Sentence: {match['Sentence']}")
            print(f"Gloss   : {match['SIGN GLOSSES']}")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("=" * 70)

print("No annotation files were modified.")
print("Review the matching results before correcting anything.")
