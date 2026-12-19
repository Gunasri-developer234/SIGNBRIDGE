import pandas as pd
from pathlib import Path

files = [
    Path("datasets/processed/isl_cslrt_sequences/isl_sequence_metadata.csv"),
    Path("results/dataset_audit/isl_cslrt_frame_extraction_report.csv"),
    Path("results/dataset_audit/isl_cslrt_landmark_video_report.csv")
]

for file in files:

    print("\n" + "=" * 65)
    print("FILE:", file)

    if not file.exists():
        print("FILE NOT FOUND")
        continue

    try:
        df = pd.read_csv(file, low_memory=False)

        print("\nCOLUMNS:")
        print(df.columns.tolist())

        print("\nFIRST 3 RECORDS:")
        print(df.head(3).to_string(index=False))

        print("\nTOTAL RECORDS:", len(df))

    except Exception as error:
        print("ERROR:", error)

print("\nFILE INSPECTION COMPLETED.")