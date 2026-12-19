from pathlib import Path
import pandas as pd
import re
from collections import Counter

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIGNER_REPORT = (
    PROJECT_ROOT
    / "results"
    / "dataset_audit"
    / "verified_signer_candidates.csv"
)

DATASET_ROOT = PROJECT_ROOT / "datasets" / "raw" / "sign project"

OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_filename(filename):
    """Create a pattern by replacing numbers and separators."""

    name = Path(filename).stem.lower()

    # Replace numbers with a common marker
    name = re.sub(r"\d+", "#", name)

    # Replace separators with spaces
    name = re.sub(r"[_\-\s()]+", " ", name)

    return name.strip()


def main():

    print("\nUNKNOWN FILENAME INVESTIGATION")
    print("=" * 55)

    if not SIGNER_REPORT.exists():
        print("Signer report not found!")
        return

    if not DATASET_ROOT.exists():
        print("Dataset folder not found!")
        return

    # Load previous signer audit
    df = pd.read_csv(SIGNER_REPORT)

    print("Columns found:", list(df.columns))

    # Check required columns
    required_columns = {"Possible_Signer", "Label", "Filename"}

    if not required_columns.issubset(df.columns):
        print("Required columns are missing.")
        print("Please check the CSV column names.")
        return

    # Select unknown videos
    unknown_df = df[
        df["Possible_Signer"].astype(str).str.lower() == "unknown"
    ].copy()

    print(f"\nUnknown videos: {len(unknown_df)}")

    # Generate filename patterns
    unknown_df["Filename_Pattern"] = (
        unknown_df["Filename"].apply(normalize_filename)
    )

    # Extract first alphabetic token
    unknown_df["First_Token"] = (
        unknown_df["Filename"]
        .astype(str)
        .str.lower()
        .apply(
            lambda x: (
                re.findall(r"[a-z]+", Path(x).stem)[0]
                if re.findall(r"[a-z]+", Path(x).stem)
                else "no_text"
            )
        )
    )

    # Pattern frequency
    pattern_counts = (
        unknown_df["Filename_Pattern"]
        .value_counts()
        .reset_index()
    )

    pattern_counts.columns = ["Filename_Pattern", "Video_Count"]

    # First-token frequency
    token_counts = (
        unknown_df["First_Token"]
        .value_counts()
        .reset_index()
    )

    token_counts.columns = ["First_Token", "Video_Count"]

    # Save reports
    unknown_df.to_csv(
        OUTPUT_DIR / "unknown_video_filename_details.csv",
        index=False
    )

    pattern_counts.to_csv(
        OUTPUT_DIR / "unknown_filename_patterns.csv",
        index=False
    )

    token_counts.to_csv(
        OUTPUT_DIR / "unknown_filename_first_tokens.csv",
        index=False
    )

    # Display results
    print("\nTOP 30 FILENAME PATTERNS")
    print("-" * 55)
    print(pattern_counts.head(30).to_string(index=False))

    print("\nTOP 30 FIRST TOKENS")
    print("-" * 55)
    print(token_counts.head(30).to_string(index=False))

    print("\nSAMPLE UNKNOWN FILENAMES")
    print("-" * 55)

    for label, group in unknown_df.groupby("Label"):

        print(f"\nCategory: {label}")

        for filename in group["Filename"].head(5):
            print("  ", filename)

    print("\nREPORTS SAVED")
    print("-" * 55)
    print("1. unknown_video_filename_details.csv")
    print("2. unknown_filename_patterns.csv")
    print("3. unknown_filename_first_tokens.csv")

    print("\nInvestigation completed!")


if __name__ == "__main__":
    main()