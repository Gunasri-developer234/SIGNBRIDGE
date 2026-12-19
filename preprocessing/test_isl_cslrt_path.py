
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "ISL_CSLRT_Corpus"
)

EXCEL_PATH = (
    DATASET_ROOT
    / "corpus_csv_files"
    / "ISL_CSLRT_Corpus details.xlsx"
)

df = pd.read_excel(EXCEL_PATH, sheet_name=0, dtype=object)

print("\nISL-CSLRT PATH DIAGNOSTIC")
print("=" * 65)

print("Dataset root:", DATASET_ROOT)
print("Dataset root exists:", DATASET_ROOT.exists())

print("\nTESTING FIRST 10 EXCEL PATHS")
print("-" * 65)

for index, value in enumerate(df["File location"].head(10)):

    print(f"\nExcel row: {index + 1}")
    print("Original:", repr(value))

    if pd.isna(value):
        print("RESULT: EMPTY PATH")
        continue

    # Normalize separators
    clean_path = str(value).strip().replace("\\", "/")

    # Remove the repeated dataset folder name
    prefix = "ISL_CSLRT_Corpus/"

    if clean_path.lower().startswith(prefix.lower()):
        clean_path = clean_path[len(prefix):]

    resolved_path = (DATASET_ROOT / clean_path).resolve()

    print("Clean path:", clean_path)
    print("Resolved path:", resolved_path)
    print("File exists:", resolved_path.is_file())

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETED")
