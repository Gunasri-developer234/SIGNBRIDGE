import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_landmarks"
    / "isl_cslrt_landmarks.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "isl_landmark_coordinate_investigation.csv"
)

df = pd.read_csv(INPUT_FILE)

coordinate_columns = [
    column for column in df.columns
    if column.endswith("_x") or column.endswith("_y")
]

issues = []

for column in coordinate_columns:

    values = pd.to_numeric(df[column], errors="coerce")

    invalid = values.notna() & ~values.between(0, 1)

    rows = df.loc[invalid]

    for index, row in rows.iterrows():

        issues.append({
            "Video_ID": row["Video_ID"],
            "Sentence_Folder": row["Sentence_Folder"],
            "Frame_Name": row["Frame_Name"],
            "Landmark_Column": column,
            "Coordinate_Value": values.loc[index],
            "Detection_Group": (
                "Pose" if column.startswith("pose_")
                else "Left Hand" if column.startswith("left_hand_")
                else "Right Hand"
            )
        })

result = pd.DataFrame(issues)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("LANDMARK COORDINATE INVESTIGATION")
print("=" * 60)

print("Out-of-range coordinate values:", len(result))

if not result.empty:

    print("\nDetection group breakdown:")

    print(result["Detection_Group"].value_counts())

    print("\nCoordinate details:")

    print(result.to_string(index=False))

print("\nInvestigation report:")
print(OUTPUT_FILE)