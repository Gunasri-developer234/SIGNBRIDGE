from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "raw" / "sign project"

OUTPUT = ROOT / "results" / "dataset_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    print("\nAMRITA MISSING CATEGORY INVESTIGATION")
    print("=" * 60)

    folders = sorted(
        [p for p in DATASET.iterdir() if p.is_dir()]
    )

    records = []

    for folder in folders:

        match = re.match(r"^(\d+)\.(.+)$", folder.name)

        if match:
            category_number = int(match.group(1))
            category_name = match.group(2)
        else:
            category_number = None
            category_name = folder.name

        videos = [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ]

        records.append({
            "Category_Number": category_number,
            "Category_Name": category_name,
            "Folder_Name": folder.name,
            "Video_Count": len(videos),
            "Video_Filenames": " | ".join(
                p.name for p in videos
            )
        })

    df = pd.DataFrame(records)

    # Identify missing category numbers
    present = set(
        df["Category_Number"].dropna().astype(int)
    )

    expected = set(range(1, 51))

    missing = sorted(expected - present)

    print("\nMISSING CATEGORY NUMBERS")
    print("-" * 60)
    print(missing)

    print("\nCATEGORY COUNT SUMMARY")
    print("-" * 60)

    print(df["Video_Count"].value_counts().sort_index())

    print("\nCATEGORIES WITH 18 VIDEOS")
    print("-" * 60)

    print(
        df[df["Video_Count"] == 18][
            ["Folder_Name", "Video_Count"]
        ].to_string(index=False)
    )

    print("\nCATEGORIES WITH 21 VIDEOS")
    print("-" * 60)

    print(
        df[df["Video_Count"] == 21][
            ["Folder_Name", "Video_Count"]
        ].to_string(index=False)
    )

    # Save complete inventory
    report = OUTPUT / "amrita_full_category_inventory.csv"

    df.to_csv(report, index=False)

    print("\nReport saved:", report)

    print("\nINVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()