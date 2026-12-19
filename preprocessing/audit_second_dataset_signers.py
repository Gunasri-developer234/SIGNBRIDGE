from pathlib import Path
import re
import pandas as pd

ROOT = Path("datasets/raw/sign project")

records = []

for folder in sorted(ROOT.iterdir()):

    if not folder.is_dir():
        continue

    for video in folder.iterdir():

        if video.suffix.lower() not in {".mp4", ".mov"}:
            continue

        filename = video.stem

        # Extract possible signer name from filename
        match = re.match(
            r"([A-Za-z]+)",
            filename
        )

        possible_signer = (
            match.group(1).lower()
            if match else "unknown"
        )

        records.append({
            "Sign_Label": folder.name,
            "Filename": video.name,
            "Possible_Signer": possible_signer
        })

df = pd.DataFrame(records)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "second_dataset_signer_audit.csv"
df.to_csv(report, index=False)

print("\nPOSSIBLE SIGNER AUDIT")
print("=" * 55)

print("Total videos:", len(df))
print("Possible filename prefixes:")
print(df["Possible_Signer"].value_counts().to_string())

print("\nUnique possible prefixes:",
      df["Possible_Signer"].nunique())

print("\nSample records:")
print(df.head(30).to_string(index=False))

print("\nReport saved to:", report)