import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

META_FILE = (
    ROOT / "datasets" / "processed" /
    "isl_training_data" / "training_metadata.csv"
)

OUTPUT_DIR = ROOT / "results" / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_classes(column_name, output_name):

    print("\n" + "=" * 60)
    print(f"ANALYSIS: {column_name}")
    print("=" * 60)

    counts = df[column_name].value_counts(dropna=False)

    print(f"Total classes: {len(counts)}")
    print(f"Total videos: {counts.sum()}")
    print(f"Minimum samples per class: {counts.min()}")
    print(f"Maximum samples per class: {counts.max()}")
    print(f"Average samples per class: {counts.mean():.2f}")

    print("\nClass distribution:")
    print(f"Classes with 1 sample: {(counts == 1).sum()}")
    print(f"Classes with 2 samples: {(counts == 2).sum()}")
    print(f"Classes with 3 samples: {(counts == 3).sum()}")
    print(f"Classes with 4 or more samples: {(counts >= 4).sum()}")

    # Save detailed class distribution
    distribution = counts.rename_axis(
        column_name
    ).reset_index(name="Video_Count")

    output_path = OUTPUT_DIR / output_name
    distribution.to_csv(output_path, index=False)

    print(f"\nDistribution saved: {output_path}")

    print("\nClasses with fewer than 4 samples:")
    print(distribution[distribution["Video_Count"] < 4].to_string(index=False))


if __name__ == "__main__":

    print("SIGNBRIDGE - TRAINING CLASS ANALYSIS")

    if not META_FILE.exists():
        print(f"ERROR: Metadata file not found: {META_FILE}")
        raise SystemExit(1)

    df = pd.read_csv(META_FILE)

    print(f"\nTotal training records: {len(df)}")

    required_columns = ["English_Sentence", "ISL_Gloss"]

    for column in required_columns:
        if column not in df.columns:
            print(f"ERROR: Required column missing: {column}")
            raise SystemExit(1)

    analyze_classes(
        "English_Sentence",
        "english_class_distribution.csv"
    )

    analyze_classes(
        "ISL_Gloss",
        "gloss_class_distribution.csv"
    )

    print("\n" + "=" * 60)
    print("CLASS ANALYSIS COMPLETED")
    print("=" * 60)