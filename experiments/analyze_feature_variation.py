
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "isl_cslrt_sequences"
    / "isl_sequences.npy"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_REPORT = OUTPUT_DIR / "feature_variation_report.csv"
SUMMARY_REPORT = OUTPUT_DIR / "feature_block_summary.csv"


# --------------------------------------------------
# FEATURE BLOCK DEFINITIONS
# --------------------------------------------------

# Expected feature layout from sequence preparation:
# Pose: 33 landmarks x 4 values = 132
# Left hand: 21 landmarks x 3 values = 63
# Right hand: 21 landmarks x 3 values = 63
# Detection indicators: 3

FEATURE_BLOCKS = {
    "Pose": (0, 132),
    "Left_Hand": (132, 195),
    "Right_Hand": (195, 258),
    "Detection_Indicators": (258, 261),
}


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("\nFEATURE VARIATION ANALYSIS")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {INPUT_FILE}"
        )

    X = np.load(INPUT_FILE)

    print(f"\nDataset shape: {X.shape}")

    if X.ndim != 3:
        raise ValueError(
            "Expected data with shape (videos, frames, features)."
        )

    videos, frames, features = X.shape

    print(f"Videos: {videos}")
    print(f"Frames per video: {frames}")
    print(f"Features per frame: {features}")

    if features != 261:
        raise ValueError(
            f"Expected 261 features, but found {features}. "
            "Check the feature layout before continuing."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset contains NaN or infinite values."
        )

    print("\nData validity: PASSED")

    # Flatten video and frame dimensions.
    # Each row now represents one frame.
    frame_data = X.reshape(-1, features)

    feature_rows = []
    block_rows = []

    # --------------------------------------------------
    # FEATURE-LEVEL ANALYSIS
    # --------------------------------------------------

    print("\nAnalysing individual features...")

    for block_name, (start, end) in FEATURE_BLOCKS.items():

        block = frame_data[:, start:end]

        for local_index in range(block.shape[1]):

            values = block[:, local_index]

            mean_value = float(np.mean(values))
            std_value = float(np.std(values))
            min_value = float(np.min(values))
            max_value = float(np.max(values))

            zero_percentage = float(
                np.mean(values == 0) * 100
            )

            feature_rows.append({
                "feature_index": start + local_index,
                "feature_block": block_name,
                "local_feature_index": local_index,
                "mean": mean_value,
                "std": std_value,
                "minimum": min_value,
                "maximum": max_value,
                "zero_percentage": zero_percentage,
                "constant": std_value < 1e-10,
                "low_variation": std_value < 1e-4
            })

        # --------------------------------------------------
        # BLOCK-LEVEL SUMMARY
        # --------------------------------------------------

        std_values = np.std(block, axis=0)
        zero_percentages = np.mean(
            block == 0, axis=0
        ) * 100

        block_rows.append({
            "feature_block": block_name,
            "number_of_features": block.shape[1],
            "constant_features": int(
                np.sum(std_values < 1e-10)
            ),
            "low_variation_features": int(
                np.sum(std_values < 1e-4)
            ),
            "average_zero_percentage": float(
                np.mean(zero_percentages)
            ),
            "features_with_over_90_percent_zeros": int(
                np.sum(zero_percentages > 90)
            ),
            "average_standard_deviation": float(
                np.mean(std_values)
            )
        })

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    feature_df = pd.DataFrame(feature_rows)
    block_df = pd.DataFrame(block_rows)

    feature_df.to_csv(FEATURE_REPORT, index=False)
    block_df.to_csv(SUMMARY_REPORT, index=False)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nFEATURE BLOCK SUMMARY")
    print("=" * 75)

    print(block_df.to_string(index=False))

    print("\nMOST ZERO-FILLED FEATURES")
    print("=" * 55)

    zero_features = feature_df.sort_values(
        "zero_percentage",
        ascending=False
    ).head(15)

    print(
        zero_features[
            [
                "feature_index",
                "feature_block",
                "zero_percentage",
                "std"
            ]
        ].to_string(index=False)
    )

    print("\nLOW-VARIATION FEATURES")
    print("=" * 55)

    low_variation = feature_df[
        feature_df["low_variation"]
    ]

    print(
        f"Total low-variation features: "
        f"{len(low_variation)}"
    )

    print("\nCONSTANT FEATURES")
    print("=" * 55)

    constant = feature_df[
        feature_df["constant"]
    ]

    print(
        f"Total constant features: {len(constant)}"
    )

    print("\nREPORTS SAVED")
    print("=" * 55)

    print(FEATURE_REPORT)
    print(SUMMARY_REPORT)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
