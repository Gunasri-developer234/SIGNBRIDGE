from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = PROJECT_ROOT / "datasets" / "annotations"


@dataclass(frozen=True)
class DatasetStatus:
    name: str
    annotation_rows: int
    valid_rows: int
    class_count: int
    signer_ids_verified: bool


def get_dataset_status() -> dict[str, DatasetStatus]:
    amrita = pd.read_csv(ANNOTATION_DIR / "amrita_annotations.csv")
    cslrt = pd.read_csv(ANNOTATION_DIR / "isl_cslrt_annotations.csv")
    return {
        "amrita": DatasetStatus(
            name="Amrita SLR",
            annotation_rows=len(amrita),
            valid_rows=int(amrita["Video_Path"].notna().sum()),
            class_count=int(amrita["Normalized_Label"].nunique()),
            signer_ids_verified=False,
        ),
        "isl_cslrt": DatasetStatus(
            name="ISL-CSLRT",
            annotation_rows=len(cslrt),
            valid_rows=int(
                (cslrt["Annotation_Status"].astype(str) == "VALID").sum()
            ),
            class_count=int(cslrt["English_Sentence"].nunique()),
            signer_ids_verified=False,
        ),
    }
