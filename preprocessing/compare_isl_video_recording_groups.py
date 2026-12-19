from pathlib import Path
import sqlite3
import re

import cv2
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "ISL_CSLRT_Corpus"
)

ANNOTATIONS_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "annotations"
    / "isl_cslrt_annotations.csv"
)

UNMAPPED_FILE = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "isl_cslrt_unmapped_videos.csv"
)

UNMAPPED_DETAILS_FILE = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "isl_unmapped_video_details.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def classify_filename(filename):

    name = filename.lower()

    if re.search(r"mvi[_-]?\d+", name):
        return "CAMERA_GENERATED_MVI"

    if re.fullmatch(r"\d+(\(\d+\))?", Path(name).stem):
        return "NUMERIC_FILENAME"

    if re.search(r"\(\d+\)", name):
        return "NUMBERED_DUPLICATE_STYLE"

    if re.search(r"bird|cat|cow|dog|fish", name):
        return "POSSIBLE_LABEL_OR_PERSON_NAME"

    if re.search(r"[a-z]", name):
        return "TEXT_BASED_FILENAME"

    return "OTHER"


def inspect_video(video_path):

    video_path = Path(video_path)

    result = {
        "Width": None,
        "Height": None,
        "FPS": None,
        "Frame_Count": None,
        "Duration_Seconds": None,
        "Resolution": "UNKNOWN",
        "Readable": False,
        "Inspection_Error": ""
    }

    if not video_path.exists():
        result["Inspection_Error"] = "FILE_NOT_FOUND"
        return result

    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            result["Inspection_Error"] = "CANNOT_OPEN_VIDEO"
            return result

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = (
            frame_count / fps
            if fps and fps > 0
            else None
        )

        result.update({
            "Width": width,
            "Height": height,
            "FPS": round(fps, 3) if fps else None,
            "Frame_Count": frame_count,
            "Duration_Seconds": (
                round(duration, 3)
                if duration is not None
                else None
            ),
            "Resolution": f"{width}x{height}",
            "Readable": True
        })

    except Exception as error:
        result["Inspection_Error"] = str(error)

    finally:
        capture.release()

    return result


# ============================================================
# STEP 1: LOAD ANNOTATIONS
# ============================================================

print("\nSTEP 1: Loading annotation files...")

if not ANNOTATIONS_FILE.exists():
    raise FileNotFoundError(ANNOTATIONS_FILE)

if not UNMAPPED_FILE.exists():
    raise FileNotFoundError(UNMAPPED_FILE)

mapped_df = pd.read_csv(ANNOTATIONS_FILE)
unmapped_df = pd.read_csv(UNMAPPED_FILE)

print("Mapped annotation records:", len(mapped_df))
print("Unmapped video records:", len(unmapped_df))


# ============================================================
# STEP 2: BUILD VIDEO INVENTORY
# ============================================================

print("\nSTEP 2: Building combined video inventory...")

records = []

# ---------------- MAPPED VIDEOS ----------------

for _, row in mapped_df.iterrows():

    video_path = Path(row["Video_Path"])

    metadata = inspect_video(video_path)

    records.append({
        "Video_Path": str(video_path),
        "Filename": video_path.name,
        "Extension": video_path.suffix.lower(),
        "Sentence_Folder": video_path.parent.name,
        "Mapping_Group": "MAPPED",
        "English_Sentence": row.get("English_Sentence", ""),
        "Sign_Gloss": row.get("Sign_Gloss", ""),
        "File_Size_MB": (
            round(video_path.stat().st_size / (1024 * 1024), 3)
            if video_path.exists()
            else None
        ),
        "Filename_Pattern": classify_filename(video_path.name),
        **metadata
    })


# ---------------- UNMAPPED VIDEOS ----------------

for _, row in unmapped_df.iterrows():

    video_path = Path(row["Video_Path"])

    metadata = inspect_video(video_path)

    records.append({
        "Video_Path": str(video_path),
        "Filename": video_path.name,
        "Extension": video_path.suffix.lower(),
        "Sentence_Folder": video_path.parent.name,
        "Mapping_Group": "UNMAPPED",
        "English_Sentence": "",
        "Sign_Gloss": "",
        "File_Size_MB": (
            round(video_path.stat().st_size / (1024 * 1024), 3)
            if video_path.exists()
            else None
        ),
        "Filename_Pattern": classify_filename(video_path.name),
        **metadata
    })


inventory_df = pd.DataFrame(records)

inventory_file = (
    OUTPUT_DIR
    / "isl_mapped_vs_unmapped_video_comparison.csv"
)

inventory_df.to_csv(inventory_file, index=False)

print("Combined video records:", len(inventory_df))
print("Inventory saved:", inventory_file)


# ============================================================
# STEP 3: COMPARE SENTENCE FOLDERS
# ============================================================

print("\nSTEP 3: Comparing sentence folders...")

folder_records = []

for folder_name, group in inventory_df.groupby("Sentence_Folder"):

    mapped = group[group["Mapping_Group"] == "MAPPED"]
    unmapped = group[group["Mapping_Group"] == "UNMAPPED"]

    folder_records.append({

        "Sentence_Folder": folder_name,

        "Mapped_Count": len(mapped),

        "Unmapped_Count": len(unmapped),

        "Total_Videos": len(group),

        "Mapped_Filenames": " | ".join(
            mapped["Filename"].astype(str)
        ),

        "Unmapped_Filenames": " | ".join(
            unmapped["Filename"].astype(str)
        ),

        "All_Resolutions": " | ".join(
            sorted(group["Resolution"].dropna().unique())
        ),

        "Mapped_Resolutions": " | ".join(
            sorted(mapped["Resolution"].dropna().unique())
        ),

        "Unmapped_Resolutions": " | ".join(
            sorted(unmapped["Resolution"].dropna().unique())
        ),

        "Mapped_Average_FPS": mapped["FPS"].mean(),

        "Unmapped_Average_FPS": unmapped["FPS"].mean(),

        "Mapped_Average_Duration": (
            mapped["Duration_Seconds"].mean()
        ),

        "Unmapped_Average_Duration": (
            unmapped["Duration_Seconds"].mean()
        )
    })


folder_df = pd.DataFrame(folder_records)

folder_file = (
    OUTPUT_DIR
    / "isl_sentence_folder_group_comparison.csv"
)

folder_df.to_csv(folder_file, index=False)

print("Sentence folders compared:", len(folder_df))
print("Folder comparison saved:", folder_file)


# ============================================================
# STEP 4: FILENAME PATTERN ANALYSIS
# ============================================================

print("\nSTEP 4: Analysing filename patterns...")

filename_summary = (
    inventory_df
    .groupby(["Mapping_Group", "Filename_Pattern"])
    .size()
    .reset_index(name="Video_Count")
)

filename_file = (
    OUTPUT_DIR
    / "isl_filename_pattern_summary.csv"
)

filename_summary.to_csv(filename_file, index=False)

print(filename_summary.to_string(index=False))


# ============================================================
# STEP 5: SQLITE DATABASE INVENTORY
# READ-ONLY: NO DATABASE MODIFICATION
# ============================================================

print("\nSTEP 5: Inspecting SQLite database files...")

database_records = []

db_files = list(DATASET_ROOT.rglob("*.db"))

for index, db_path in enumerate(db_files, start=1):

    record = {
        "Database_Path": str(db_path),
        "Database_Filename": db_path.name,
        "Size_MB": round(
            db_path.stat().st_size / (1024 * 1024), 3
        ),
        "SQLite_Database": False,
        "Tables": "",
        "Table_Count": 0,
        "Inspection_Status": ""
    }

    try:

        # Open database in read-only mode.
        connection = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro",
            uri=True
        )

        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """)

        tables = [row[0] for row in cursor.fetchall()]

        record["SQLite_Database"] = True
        record["Tables"] = " | ".join(tables)
        record["Table_Count"] = len(tables)
        record["Inspection_Status"] = "READ_ONLY_SUCCESS"

        connection.close()

    except Exception as error:

        record["Inspection_Status"] = (
            "ERROR: " + str(error)[:200]
        )

    database_records.append(record)

    if index % 50 == 0:
        print(f"Inspected {index}/{len(db_files)} database files")


database_df = pd.DataFrame(database_records)

database_file = (
    OUTPUT_DIR
    / "isl_sqlite_database_inventory.csv"
)

database_df.to_csv(database_file, index=False)


# ============================================================
# STEP 6: PRINT SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ISL VIDEO RECORDING GROUP INVESTIGATION")
print("=" * 60)

print("\nTOTAL VIDEO RECORDS")

print(
    inventory_df["Mapping_Group"]
    .value_counts()
    .to_string()
)

print("\nRESOLUTION BY GROUP")

print(
    pd.crosstab(
        inventory_df["Mapping_Group"],
        inventory_df["Resolution"]
    ).to_string()
)

print("\nFILENAME PATTERNS")

print(filename_summary.to_string(index=False))

print("\nDATABASE SUMMARY")

if not database_df.empty:

    print(
        database_df["Inspection_Status"]
        .value_counts()
        .to_string()
    )

    print(
        "SQLite databases:",
        database_df["SQLite_Database"].sum()
    )

    print(
        "Databases containing tables:",
        (database_df["Table_Count"] > 0).sum()
    )

else:
    print("No .db files found.")


print("\n" + "=" * 60)
print("INVESTIGATION COMPLETED")
print("=" * 60)

print("\nGenerated reports:")

print(inventory_file)
print(folder_file)
print(filename_file)
print(database_file)