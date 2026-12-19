import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.video_features import FEATURE_COUNT, FRAME_COUNT, MediaPipeVideoFeatureExtractor

import pandas as pd


ANNOTATION_PATH = PROJECT_ROOT / "datasets" / "annotations" / "amrita_annotations.csv"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed" / "amrita_isolated_sequences"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract normalized MediaPipe sequences for Amrita SLR only."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N records for a quick smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory. Existing outputs are never overwritten.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not ANNOTATION_PATH.is_file():
        raise FileNotFoundError(f"Amrita annotation file not found: {ANNOTATION_PATH}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_path = output_dir / "X_sequences.npy"
    metadata_path = output_dir / "metadata.csv"
    failure_path = output_dir / "extraction_failures.csv"
    if any(path.exists() for path in (sequence_path, metadata_path, failure_path)):
        raise FileExistsError(
            f"Output already exists under {output_dir}; choose a new --output-dir "
            "to preserve earlier extraction results."
        )

    annotations = pd.read_csv(ANNOTATION_PATH)
    required = {"Video_Path", "Normalized_Label"}
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"Amrita annotations are missing columns: {sorted(missing)}")
    if annotations[list(required)].isna().any().any():
        raise ValueError("Amrita annotations contain missing paths or labels.")
    if annotations["Video_Path"].duplicated().any():
        raise ValueError("Amrita annotations contain duplicate video paths.")
    if annotations.groupby("Class_ID")["Normalized_Label"].nunique().gt(1).any():
        raise ValueError("A Class_ID maps to multiple normalized labels.")
    if args.limit is not None:
        annotations = annotations.head(args.limit)
    annotations = annotations.reset_index(drop=True)

    sequences = np.empty(
        (len(annotations), FRAME_COUNT, FEATURE_COUNT),
        dtype=np.float32,
    )
    metadata = []
    failures = []

    with MediaPipeVideoFeatureExtractor() as extractor:
        for index, row in annotations.iterrows():
            relative_path = Path(str(row["Video_Path"]))
            video_path = (
                relative_path
                if relative_path.is_absolute()
                else PROJECT_ROOT / relative_path
            )
            print(
                f"Extracting {index + 1}/{len(annotations)}: {relative_path}",
                flush=True,
            )
            try:
                sequences[index] = extractor.extract(video_path)
                metadata.append(
                    {
                        "Video_Path": str(relative_path),
                        "Normalized_Label": str(row["Normalized_Label"]),
                        "Class_ID": int(row["Class_ID"]),
                        "Sequence_Index": index,
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "Video_Path": str(relative_path),
                        "Error": f"{type(error).__name__}: {error}",
                    }
                )
            if (index + 1) % 50 == 0 or index + 1 == len(annotations):
                print(f"Processed {index + 1}/{len(annotations)} videos")

    if failures:
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        raise RuntimeError(
            f"{len(failures)} videos failed extraction. "
            f"Details saved to {failure_path}; no training arrays were saved."
        )

    temporary_sequence_path = output_dir / "X_sequences.pending.npy"
    with temporary_sequence_path.open("wb") as file:
        np.save(file, sequences, allow_pickle=False)
    temporary_sequence_path.replace(sequence_path)
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    print("Sequence shape:", sequences.shape)
    print("Sequences:", sequence_path)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
