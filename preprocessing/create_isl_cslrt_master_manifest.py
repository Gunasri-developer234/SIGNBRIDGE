import pandas as pd
import re
from pathlib import Path

# ============================================================
# SIGNBRIDGE - ISL-CSLRT MASTER DATASET MANIFEST
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = ROOT / "datasets/annotations/isl_cslrt_annotations.csv"
INVENTORY_FILE = ROOT / "results/dataset_audit/isl_mapped_vs_unmapped_video_comparison.csv"

OUTPUT_FILE = ROOT / "datasets/annotations/isl_cslrt_master_manifest.csv"
SUMMARY_FILE = ROOT / "results/dataset_audit/isl_cslrt_master_manifest_summary.csv"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_path(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().replace("\\", "/")
    value = re.sub(r"/+", "/", value)

    return value.lower()


def find_column(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def get_series(df, column):
    if column is None:
        return pd.Series([""] * len(df), index=df.index)

    return df[column].fillna("")


# ============================================================
# STEP 1: LOAD FILES
# ============================================================

print("\n" + "=" * 65)
print("SIGNBRIDGE - MASTER DATASET MANIFEST")
print("=" * 65)

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(ANNOTATION_FILE)

if not INVENTORY_FILE.exists():
    raise FileNotFoundError(INVENTORY_FILE)

print("\nSTEP 1: Loading annotation files...")

annotations = pd.read_csv(ANNOTATION_FILE)
inventory = pd.read_csv(INVENTORY_FILE)

print("Mapped annotation records:", len(annotations))
print("Video inventory records:", len(inventory))


# ============================================================
# STEP 2: IDENTIFY COLUMNS
# ============================================================

annotation_path_col = find_column(
    annotations,
    ["Video_Path", "Relative_Video_Path"]
)

inventory_path_col = find_column(
    inventory,
    ["Video_Path", "Relative_Video_Path"]
)

english_col = find_column(
    annotations,
    ["English_Sentence", "Sentence"]
)

gloss_col = find_column(
    annotations,
    ["Sign_Gloss", "Gloss", "ISL_Gloss"]
)

status_col = find_column(
    annotations,
    ["Annotation_Status", "Status"]
)

if any(x is None for x in [
    annotation_path_col,
    inventory_path_col,
    english_col,
    gloss_col
]):
    raise ValueError(
        "Required columns are missing. Check the input CSV headers."
    )


# ============================================================
# STEP 3: PREPARE MATCHING KEYS
# ============================================================

print("\nSTEP 2: Preparing matching keys...")

annotations = annotations.copy()
inventory = inventory.copy()

annotations["_match_key"] = (
    annotations[annotation_path_col].apply(normalize_path)
)

inventory["_match_key"] = (
    inventory[inventory_path_col].apply(normalize_path)
)

annotations["_filename_key"] = (
    annotations[annotation_path_col]
    .astype(str)
    .apply(lambda x: Path(x.replace("\\", "/")).name.lower())
)

inventory["_filename_key"] = (
    inventory[inventory_path_col]
    .astype(str)
    .apply(lambda x: Path(x.replace("\\", "/")).name.lower())
)

if annotations["_match_key"].duplicated().any():
    raise ValueError("Duplicate annotation video paths detected.")

if inventory["_match_key"].duplicated().any():
    raise ValueError("Duplicate inventory video paths detected.")


# ============================================================
# STEP 4: MATCH BY FULL PATH
# ============================================================

print("\nSTEP 3: Matching videos by full path...")

annotation_lookup = annotations.set_index("_match_key")

matched = inventory["_match_key"].isin(annotation_lookup.index)

print("Path-based matches:", int(matched.sum()))


# ============================================================
# STEP 5: UNIQUE FILENAME FALLBACK
# ============================================================

print("\nSTEP 4: Checking unmatched videos by filename...")

annotation_name_counts = annotations["_filename_key"].value_counts()
inventory_name_counts = inventory["_filename_key"].value_counts()

unique_annotation_names = set(
    annotation_name_counts[annotation_name_counts == 1].index
)

unique_inventory_names = set(
    inventory_name_counts[inventory_name_counts == 1].index
)

safe_names = unique_annotation_names.intersection(
    unique_inventory_names
)

filename_lookup = (
    annotations[
        annotations["_filename_key"].isin(safe_names)
    ]
    .set_index("_filename_key")
)

matched_annotation_indices = {}

for idx, row in inventory.iterrows():

    path_key = row["_match_key"]

    if path_key in annotation_lookup.index:
        matched_annotation_indices[idx] = (
            annotation_lookup.loc[path_key]
        )
        continue

    filename_key = row["_filename_key"]

    if filename_key in filename_lookup.index:
        matched_annotation_indices[idx] = (
            filename_lookup.loc[filename_key]
        )

print(
    "Total matched videos:",
    len(matched_annotation_indices)
)


# ============================================================
# STEP 6: BUILD MASTER MANIFEST
# ============================================================

print("\nSTEP 5: Building master manifest...")

def annotation_value(index, column):
    if index not in matched_annotation_indices:
        return ""

    return matched_annotation_indices[index][column]


master = pd.DataFrame()

master["Video_Path"] = get_series(
    inventory, inventory_path_col
)

relative_col = find_column(
    inventory,
    ["Relative_Path", "Relative_Video_Path"]
)

master["Relative_Video_Path"] = get_series(
    inventory, relative_col
)

master["Filename"] = get_series(
    inventory, find_column(inventory, ["Filename"])
)

master["Sentence_Folder"] = get_series(
    inventory,
    find_column(inventory, ["Parent_Folder", "Sentence_Folder"])
)

master["English_Sentence"] = [
    annotation_value(i, english_col)
    for i in inventory.index
]

master["ISL_Gloss"] = [
    annotation_value(i, gloss_col)
    for i in inventory.index
]

master["Resolution"] = get_series(
    inventory, find_column(inventory, ["Resolution", "Resolution_Group"])
)

master["Width"] = get_series(
    inventory, find_column(inventory, ["Width"])
)

master["Height"] = get_series(
    inventory, find_column(inventory, ["Height"])
)

master["FPS"] = get_series(
    inventory, find_column(inventory, ["FPS"])
)

master["Frame_Count"] = get_series(
    inventory, find_column(inventory, ["Frame_Count"])
)

master["Duration_Seconds"] = get_series(
    inventory, find_column(inventory, ["Duration_Seconds"])
)

master["Extension"] = get_series(
    inventory, find_column(inventory, ["Extension"])
)

master["File_Size_MB"] = get_series(
    inventory, find_column(inventory, ["File_Size_MB"])
)

master["Video_Readable"] = get_series(
    inventory, find_column(inventory, ["Video_Readable"])
)

# Preserve the existing inventory grouping.

mapping_col = find_column(
    inventory,
    ["Mapping_Group"]
)

if mapping_col is not None:
    master["Mapping_Group"] = (
        inventory[mapping_col].fillna("").astype(str).str.upper()
    )
else:
    master["Mapping_Group"] = ""

# Identify annotation status.

master["Annotation_Status"] = "UNVERIFIED"

for i in inventory.index:

    if i in matched_annotation_indices:

        original_status = (
            annotation_value(i, status_col)
            if status_col is not None
            else "VALID"
        )

        master.at[i, "Annotation_Status"] = (
            str(original_status).strip()
            if str(original_status).strip()
            else "VALID"
        )

# Folder names are not treated as verified annotations.

master["Sentence_Source"] = ""

for i in inventory.index:

    if i in matched_annotation_indices:
        master.at[i, "Sentence_Source"] = "VALIDATED_ANNOTATION"
    else:
        master.at[i, "Sentence_Source"] = "FOLDER_NAME_ONLY"

# No signer IDs have been verified.

master["Signer_ID"] = "NOT_VERIFIED"

# Current supervised eligibility.

master["Current_Supervised_Set"] = "NO"

eligible = (
    master["Mapping_Group"].eq("MAPPED")
    & master["Annotation_Status"].eq("VALID")
    & master["English_Sentence"].astype(str).str.strip().ne("")
    & master["ISL_Gloss"].astype(str).str.strip().ne("")
)

master.loc[eligible, "Current_Supervised_Set"] = "YES"


# ============================================================
# STEP 7: QUALITY CHECKS
# ============================================================

print("\nSTEP 6: Running quality checks...")

duplicate_paths = master["Video_Path"].duplicated().sum()

missing_paths = master["Video_Path"].astype(str).str.strip().eq("").sum()

missing_sentences = (
    master["English_Sentence"].astype(str).str.strip().eq("").sum()
)

missing_glosses = (
    master["ISL_Gloss"].astype(str).str.strip().eq("").sum()
)

print("Total records:", len(master))
print("Duplicate paths:", duplicate_paths)
print("Missing paths:", missing_paths)
print("Missing English sentences:", missing_sentences)
print("Missing glosses:", missing_glosses)

if duplicate_paths or missing_paths:
    raise ValueError("Master manifest path validation failed.")


# ============================================================
# STEP 8: SAVE MASTER MANIFEST
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

master.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nMaster manifest saved:")
print(OUTPUT_FILE)


# ============================================================
# STEP 9: SUMMARY REPORT
# ============================================================

summary_rows = [
    ("Total_Videos", len(master)),
    ("Mapped_Videos", int((master["Mapping_Group"] == "MAPPED").sum())),
    ("Unmapped_Videos", int((master["Mapping_Group"] == "UNMAPPED").sum())),
    ("Current_Supervised_Videos", int((master["Current_Supervised_Set"] == "YES").sum())),
    ("Unverified_Annotations", int((master["Annotation_Status"] == "UNVERIFIED").sum())),
    ("Missing_English_Sentences", int(missing_sentences)),
    ("Missing_ISL_Glosses", int(missing_glosses)),
    ("Verified_Signer_IDs", 0)
]

summary_df = pd.DataFrame(
    summary_rows,
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nSummary report saved:")
print(SUMMARY_FILE)


# ============================================================
# STEP 10: FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("MASTER DATASET MANIFEST COMPLETED")
print("=" * 65)

print("\nMapping groups:")
print(master["Mapping_Group"].value_counts().to_string())

print("\nAnnotation status:")
print(master["Annotation_Status"].value_counts().to_string())

print("\nCurrent supervised videos:")
print(
    int((master["Current_Supervised_Set"] == "YES").sum())
)

print("\nSigner IDs: NOT VERIFIED")

print("\nGenerated files:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nSIGNBRIDGE manifest preparation completed.")