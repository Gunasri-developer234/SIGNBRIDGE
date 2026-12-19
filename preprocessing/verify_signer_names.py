from pathlib import Path
from collections import Counter
import pandas as pd
import re

ROOT = Path("datasets/raw/sign project")

KNOWN_SIGNERS = [
    "krishnaraj",
    "manideep",
    "nachiketh"
]

records = []

for folder in sorted(ROOT.iterdir()):

    if not folder.is_dir():
        continue

    label = folder.name

    for video in folder.iterdir():

        if video.suffix.lower() not in {".mp4", ".mov"}:
            continue

        filename = video.stem.lower()

        # Remove spaces and special characters
        clean_name = re.sub(r"[^a-z0-9]", "", filename)

        signer = "unknown"

        for name in KNOWN_SIGNERS:
            if clean_name.startswith(name):
                signer = name
                break

        records.append({
            "Label": label,
            "Filename": video.name,
            "Possible_Signer": signer
        })

df = pd.DataFrame(records)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "verified_signer_candidates.csv"
df.to_csv(report, index=False)

print("\nSIGNER CANDIDATE SUMMARY")
print("=" * 55)

print("Total videos:", len(df))

print("\nVideos by possible signer:")
print(df["Possible_Signer"].value_counts().to_string())

print("\nSigner distribution by category:")
print(
    pd.crosstab(
        df["Label"],
        df["Possible_Signer"]
    ).to_string()
)

print("\nReport saved to:", report)