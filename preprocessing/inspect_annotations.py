import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "datasets" / "raw"

print("\nSIGNBRIDGE - ANNOTATION INSPECTION")
print("=" * 65)

for dataset in DATASET_ROOT.iterdir():

    if not dataset.is_dir():
        continue

    print(f"\nDATASET: {dataset.name}")
    print("-" * 65)

    for file in dataset.rglob("*"):

        if not file.is_file():
            continue

        ext = file.suffix.lower()

        if ext == ".csv":
            try:
                df = pd.read_csv(file)

                print("\nCSV:", file.relative_to(dataset))
                print("Shape:", df.shape)
                print("Columns:", list(df.columns))
                print("\nFirst 10 rows:")
                print(df.head(10).to_string(index=False))

            except Exception as e:
                print("CSV error:", file.name, e)

        elif ext in [".xlsx", ".xls"]:
            try:
                excel = pd.ExcelFile(file)

                print("\nEXCEL:", file.relative_to(dataset))
                print("Sheets:", excel.sheet_names)

                for sheet in excel.sheet_names:
                    df = pd.read_excel(file, sheet_name=sheet)

                    print("\nSheet:", sheet)
                    print("Shape:", df.shape)
                    print("Columns:", list(df.columns))
                    print(df.head(5).to_string(index=False))

            except Exception as e:
                print("Excel error:", file.name, e)

        elif ext == ".txt":
            try:
                print("\nTEXT FILE:", file.relative_to(dataset))
                print(file.read_text(
                    encoding="utf-8",
                    errors="replace"
                )[:3000])

            except Exception as e:
                print("Text error:", file.name, e)

print("\nANNOTATION INSPECTION COMPLETED")