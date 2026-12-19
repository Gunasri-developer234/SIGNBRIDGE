
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXCEL_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "ISL_CSLRT_Corpus"
    / "corpus_csv_files"
    / "ISL_CSLRT_Corpus details.xlsx"
)

df = pd.read_excel(EXCEL_PATH, sheet_name=0, dtype=object)

print("\nEXCEL PATH INSPECTION")
print("=" * 65)

print("Columns:", df.columns.tolist())
print("Total rows:", len(df))

print("\nFIRST 20 ORIGINAL PATH VALUES")
print("-" * 65)

for index, value in enumerate(df["File location"].head(20)):
    print(f"Row {index + 1}: {repr(value)}")
    print("Type:", type(value).__name__)

print("\nPATH VALUE SUMMARY")
print("-" * 65)

print("Empty values:", df["File location"].isna().sum())

print("\nSAMPLE SENTENCES")
print("-" * 65)

for value in df["Sentences"].head(10):
    print(repr(value))

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
