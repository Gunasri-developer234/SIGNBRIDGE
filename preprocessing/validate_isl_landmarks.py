import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# SIGNBRIDGE - LANDMARK QUALITY VALIDATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_landmarks"
    / "isl_cslrt_landmarks.csv"
)

REPORT_DIR = PROJECT_ROOT / "results" / "dataset_audit"

OVERALL_REPORT = REPORT_DIR / "isl_landmark_quality_report.csv"
VIDEO_REPORT = REPORT_DIR / "isl_landmark_video_quality.csv"
INVALID_REPORT = REPORT_DIR / "isl_landmark_invalid_records.csv"
MISSING_REPORT = REPORT_DIR / "isl_landmark_missing_detections.csv"

COORDINATE_WARNING_REPORT = (
    REPORT_DIR / "isl_landmark_coordinate_warnings.csv"
)

# ============================================================
# EXPECTED LANDMARK CONFIGURATION
# ============================================================

POSE_POINTS = 33
HAND_POINTS = 21

EXPECTED_LANDMARK_COLUMNS = (
    POSE_POINTS * 4 + HAND_POINTS * 3 * 2
)

EXPECTED_RECORDS = 10533
EXPECTED_VIDEOS = 492

# ============================================================
# GENERATE LANDMARK COLUMNS
# ============================================================

def generate_columns():

    pose = []
    left = []
    right = []

    for i in range(POSE_POINTS):

        pose.extend([
            f"pose_{i}_x",
            f"pose_{i}_y",
            f"pose_{i}_z",
            f"pose_{i}_visibility"
        ])

    for i in range(HAND_POINTS):

        left.extend([
            f"left_hand_{i}_x",
            f"left_hand_{i}_y",
            f"left_hand_{i}_z"
        ])

        right.extend([
            f"right_hand_{i}_x",
            f"right_hand_{i}_y",
            f"right_hand_{i}_z"
        ])

    return pose, left, right


POSE_COLUMNS, LEFT_COLUMNS, RIGHT_COLUMNS = generate_columns()

ALL_LANDMARK_COLUMNS = (
    POSE_COLUMNS + LEFT_COLUMNS + RIGHT_COLUMNS
)

COORDINATE_COLUMNS = [
    c for c in ALL_LANDMARK_COLUMNS
    if c.endswith("_x") or c.endswith("_y")
]

VISIBILITY_COLUMNS = [
    c for c in POSE_COLUMNS
    if c.endswith("_visibility")
]

METADATA_COLUMNS = [
    "Video_ID",
    "Sentence_Folder",
    "Frame_Name",
    "Frame_Path",
    "Pose_Detected",
    "Left_Hand_Detected",
    "Right_Hand_Detected"
]

# ============================================================
# DETECTION FLAG VALIDATION
# ============================================================

def parse_detection_flags(df):

    mapping = {
        "true": True,
        "false": False
    }

    issues = []

    for col in [
        "Pose_Detected",
        "Left_Hand_Detected",
        "Right_Hand_Detected"
    ]:

        original = (
            df[col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        parsed = original.map(mapping)

        bad = parsed.isna()

        if bad.any():

            issues.append({
                "Issue_Type": "Invalid_Detection_Flag",
                "Column": col,
                "Count": int(bad.sum())
            })

        df[col] = parsed

    return issues


# ============================================================
# NUMERIC VALUE VALIDATION
# ============================================================

def numeric_columns(df):

    converted = {}
    issues = []

    for col in ALL_LANDMARK_COLUMNS:

        raw = df[col]

        values = pd.to_numeric(
            raw,
            errors="coerce"
        )

        nonnumeric = (
            raw.notna()
            & values.isna()
        )

        if nonnumeric.any():

            issues.append({
                "Issue_Type": "Non_Numeric_Landmark_Value",
                "Column": col,
                "Count": int(nonnumeric.sum())
            })

        finite = values.dropna().to_numpy(dtype=float)

        nonfinite_count = int(
            (~np.isfinite(finite)).sum()
        )

        if nonfinite_count:

            issues.append({
                "Issue_Type": "Non_Finite_Value",
                "Column": col,
                "Count": nonfinite_count
            })

        converted[col] = values

    return converted, issues


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("SIGNBRIDGE - LANDMARK QUALITY VALIDATION")
    print("=" * 65)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Landmark CSV not found:\n{INPUT_FILE}"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------------

    print("\nSTEP 1: Loading landmark data...")

    df = pd.read_csv(INPUT_FILE)

    print("Records loaded:", len(df))
    print("Columns loaded:", len(df.columns))

    missing_metadata = [
        c for c in METADATA_COLUMNS
        if c not in df.columns
    ]

    missing_landmarks = [
        c for c in ALL_LANDMARK_COLUMNS
        if c not in df.columns
    ]

    if missing_metadata or missing_landmarks:

        raise ValueError(
            f"Missing metadata columns: {missing_metadata}\n"
            f"Missing landmark columns: {missing_landmarks}"
        )

    # --------------------------------------------------------
    # STEP 2: CHECK LANDMARK STRUCTURE
    # --------------------------------------------------------

    print("\nSTEP 2: Checking landmark structure...")

    landmark_column_count = sum(
        c in df.columns
        for c in ALL_LANDMARK_COLUMNS
    )

    print(
        "Expected landmark columns:",
        EXPECTED_LANDMARK_COLUMNS
    )

    print(
        "Available landmark columns:",
        landmark_column_count
    )

    # --------------------------------------------------------
    # STEP 3: CHECK RECORDS
    # --------------------------------------------------------

    print("\nSTEP 3: Checking records...")

    total_records = len(df)

    total_videos = df["Video_ID"].nunique()

    duplicate_records = int(
        df.duplicated(
            subset=["Video_ID", "Frame_Name"]
        ).sum()
    )

    missing_metadata_values = int(
        df[METADATA_COLUMNS].isna().any(axis=1).sum()
    )

    print("Total records:", total_records)
    print("Unique videos:", total_videos)
    print("Duplicate frame records:", duplicate_records)

    print(
        "Rows with missing required metadata:",
        missing_metadata_values
    )

    # --------------------------------------------------------
    # STEP 4: CHECK DETECTION FLAGS
    # --------------------------------------------------------

    print("\nSTEP 4: Checking detection flags...")

    flag_issues = parse_detection_flags(df)

    detection_counts = {}

    for col in [
        "Pose_Detected",
        "Left_Hand_Detected",
        "Right_Hand_Detected"
    ]:

        detection_counts[col] = int(
            df[col].fillna(False).sum()
        )

        print(
            col,
            "detected:",
            detection_counts[col]
        )

    # --------------------------------------------------------
    # STEP 5: CHECK LANDMARK VALUES
    # --------------------------------------------------------

    print("\nSTEP 5: Checking landmark values...")

    numeric_values, value_issues = numeric_columns(df)

    # --------------------------------------------------------
    # COORDINATE RANGE WARNINGS
    # --------------------------------------------------------

    coordinate_warnings = []

    for col in COORDINATE_COLUMNS:

        values = numeric_values[col]

        outside = (
            values.notna()
            & ((values < 0) | (values > 1))
        )

        count = int(outside.sum())

        if count:

            coordinate_warnings.append({

                "Column": col,

                "Out_Of_Range_Value_Count": count,

                "Affected_Frame_Count": count,

                "Minimum_Value": float(
                    values[outside].min()
                ),

                "Maximum_Value": float(
                    values[outside].max()
                )

            })

    # --------------------------------------------------------
    # VISIBILITY RANGE VALIDATION
    # --------------------------------------------------------

    visibility_issues = []

    for col in VISIBILITY_COLUMNS:

        values = numeric_values[col]

        invalid = (
            values.notna()
            & ((values < 0) | (values > 1))
        )

        if invalid.any():

            visibility_issues.append({

                "Issue_Type": "Visibility_Out_Of_Range",

                "Column": col,

                "Count": int(invalid.sum())

            })

    # --------------------------------------------------------
    # DETECTION AND LANDMARK CONSISTENCY
    # --------------------------------------------------------

    consistency_issues = []

    groups = [

        ("Pose_Detected", POSE_COLUMNS, "Pose"),

        ("Left_Hand_Detected", LEFT_COLUMNS, "Left_Hand"),

        ("Right_Hand_Detected", RIGHT_COLUMNS, "Right_Hand")

    ]

    for flag_col, cols, group_name in groups:

        group = pd.DataFrame({
            c: numeric_values[c]
            for c in cols
        })

        all_missing = group.isna().all(axis=1)

        any_missing = group.isna().any(axis=1)

        detected = df[flag_col].eq(True)

        undetected = df[flag_col].eq(False)

        inconsistent = (
            (detected & any_missing)
            | (undetected & ~all_missing)
        )

        if inconsistent.any():

            consistency_issues.append({

                "Issue_Type": "Detection_Landmark_Inconsistency",

                "Column": group_name,

                "Count": int(inconsistent.sum())

            })

    print(
        "Coordinate range warnings:",
        sum(x["Out_Of_Range_Value_Count"] for x in coordinate_warnings)
    )

    print(
        "Visibility range issue columns:",
        len(visibility_issues)
    )

    print(
        "Numeric/non-finite issue entries:",
        sum(x["Count"] for x in value_issues)
    )

    print(
        "Detection consistency issue groups:",
        len(consistency_issues)
    )

    # --------------------------------------------------------
    # STEP 6: MISSING DETECTION REPORT
    # --------------------------------------------------------

    print("\nSTEP 6: Generating missing detection report...")

    missing_detection_df = df[

        df[
            [
                "Pose_Detected",
                "Left_Hand_Detected",
                "Right_Hand_Detected"
            ]
        ].ne(True).any(axis=1)

    ][
        [
            "Video_ID",
            "Sentence_Folder",
            "Frame_Name",
            "Pose_Detected",
            "Left_Hand_Detected",
            "Right_Hand_Detected"
        ]
    ]

    missing_detection_df.to_csv(
        MISSING_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # STEP 7: VIDEO LEVEL QUALITY REPORT
    # --------------------------------------------------------

    print("\nSTEP 7: Generating video-level report...")

    video_report = (

        df.groupby(
            ["Video_ID", "Sentence_Folder"],
            dropna=False
        )

        .agg(

            Total_Frames=("Frame_Name", "count"),

            Pose_Detected=("Pose_Detected", "sum"),

            Left_Hand_Detected=("Left_Hand_Detected", "sum"),

            Right_Hand_Detected=("Right_Hand_Detected", "sum")

        )

        .reset_index()

    )

    for group in [
        "Pose",
        "Left_Hand",
        "Right_Hand"
    ]:

        video_report[f"{group}_Detection_Percent"] = (

            video_report[f"{group}_Detected"]

            / video_report["Total_Frames"]

            * 100

        ).round(2)

    video_report["Hand_Detection_Concern"] = (

        (video_report["Left_Hand_Detection_Percent"] < 20)

        | (video_report["Right_Hand_Detection_Percent"] < 20)

    )

    video_report.to_csv(
        VIDEO_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # STEP 8: INVALID RECORD REPORT
    # --------------------------------------------------------

    print("\nSTEP 8: Generating invalid record report...")

    invalid_rows = (
        value_issues
        + visibility_issues
        + consistency_issues
        + flag_issues
    )

    if duplicate_records:

        invalid_rows.append({

            "Issue_Type": "Duplicate_Frame_Records",

            "Column": "Video_ID+Frame_Name",

            "Count": duplicate_records

        })

    if missing_metadata_values:

        invalid_rows.append({

            "Issue_Type": "Missing_Required_Metadata",

            "Column": "Metadata",

            "Count": missing_metadata_values

        })

    pd.DataFrame(

        invalid_rows,

        columns=["Issue_Type", "Column", "Count"]

    ).to_csv(

        INVALID_REPORT,

        index=False,

        encoding="utf-8-sig"

    )

    # --------------------------------------------------------
    # COORDINATE WARNING REPORT
    # --------------------------------------------------------

    pd.DataFrame(

        coordinate_warnings,

        columns=[
            "Column",
            "Out_Of_Range_Value_Count",
            "Affected_Frame_Count",
            "Minimum_Value",
            "Maximum_Value"
        ]

    ).to_csv(

        COORDINATE_WARNING_REPORT,

        index=False,

        encoding="utf-8-sig"

    )

    # --------------------------------------------------------
    # STEP 9: SUMMARY REPORT
    # --------------------------------------------------------

    print("\nSTEP 9: Generating summary report...")

    pose_count = detection_counts["Pose_Detected"]

    left_count = detection_counts["Left_Hand_Detected"]

    right_count = detection_counts["Right_Hand_Detected"]

    def percentage(value):

        return round(
            value / total_records * 100,
            2
        ) if total_records else 0

    summary = [

        ("Total_Records", total_records),

        ("Expected_Records", EXPECTED_RECORDS),

        ("Unique_Videos", total_videos),

        ("Expected_Videos", EXPECTED_VIDEOS),

        ("Landmark_Columns", landmark_column_count),

        ("Expected_Landmark_Columns", EXPECTED_LANDMARK_COLUMNS),

        ("Duplicate_Frame_Records", duplicate_records),

        ("Missing_Required_Metadata_Rows", missing_metadata_values),

        ("Pose_Detected_Frames", pose_count),

        ("Pose_Detection_Percent", percentage(pose_count)),

        ("Left_Hand_Detected_Frames", left_count),

        ("Left_Hand_Detection_Percent", percentage(left_count)),

        ("Right_Hand_Detected_Frames", right_count),

        ("Right_Hand_Detection_Percent", percentage(right_count)),

        (
            "Coordinate_Out_Of_Range_Warnings",
            sum(x["Out_Of_Range_Value_Count"] for x in coordinate_warnings)
        ),

        ("Visibility_Range_Issue_Columns", len(visibility_issues)),

        (
            "Numeric_Or_Non_Finite_Issue_Entries",
            sum(x["Count"] for x in value_issues)
        ),

        ("Detection_Consistency_Issue_Groups", len(consistency_issues)),

        (
            "Invalid_Detection_Flag_Issues",
            sum(x["Count"] for x in flag_issues)
        )

    ]

    pd.DataFrame(

        summary,

        columns=["Metric", "Value"]

    ).to_csv(

        OVERALL_REPORT,

        index=False,

        encoding="utf-8-sig"

    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    structural_checks_passed = (

        total_records == EXPECTED_RECORDS

        and total_videos == EXPECTED_VIDEOS

        and landmark_column_count == EXPECTED_LANDMARK_COLUMNS

        and duplicate_records == 0

        and missing_metadata_values == 0

        and not visibility_issues

        and not value_issues

        and not consistency_issues

        and not flag_issues

    )

    print("\n" + "=" * 65)

    print("LANDMARK QUALITY VALIDATION COMPLETED")

    print("=" * 65)

    print("Total records:", total_records)

    print("Unique videos:", total_videos)

    print("Pose detection:", percentage(pose_count), "%")

    print("Left hand detection:", percentage(left_count), "%")

    print("Right hand detection:", percentage(right_count), "%")

    print("Duplicate records:", duplicate_records)

    print(
        "Coordinate range warnings (not errors):",
        sum(x["Out_Of_Range_Value_Count"] for x in coordinate_warnings)
    )

    print("Visibility issues:", len(visibility_issues))

    print(
        "Numeric/non-finite issue entries:",
        sum(x["Count"] for x in value_issues)
    )

    print("Detection consistency issue groups:", len(consistency_issues))

    print("\nReports saved:")

    for path in [
        OVERALL_REPORT,
        VIDEO_REPORT,
        INVALID_REPORT,
        MISSING_REPORT,
        COORDINATE_WARNING_REPORT
    ]:

        print(path)

    if structural_checks_passed:

        print("\nSTRUCTURAL VALIDATION PASSED")

        print(
            "Coordinate warnings are retained separately "
            "and do not fail validation."
        )

    else:

        print("\nSTRUCTURAL VALIDATION REQUIRES INVESTIGATION")

    print("\nSIGNBRIDGE VALIDATION FINISHED.")


if __name__ == "__main__":

    main()