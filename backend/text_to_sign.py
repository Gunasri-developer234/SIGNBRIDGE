from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_PATH = (
    PROJECT_ROOT / "datasets" / "annotations" / "isl_cslrt_annotations.csv"
)


@dataclass(frozen=True)
class SignLookupResult:
    supported: bool
    english_sentence: str
    gloss_sequence: tuple[str, ...]
    video_paths: tuple[Path, ...]
    message: str


class TextToSignLookup:
    """Exact phrase retrieval from existing annotations; no generated grammar."""

    def __init__(self, annotations_path: Path = ANNOTATIONS_PATH):
        self.annotations = pd.read_csv(annotations_path)
        self.annotations["English_Sentence"] = (
            self.annotations["English_Sentence"].astype(str).str.strip().str.lower()
        )

    def lookup(self, english_text: str) -> SignLookupResult:
        query = " ".join(english_text.lower().strip().split())
        if not query:
            return SignLookupResult(False, "", (), (), "Enter an English sentence.")

        matches = self.annotations[
            (self.annotations["English_Sentence"] == query)
            & (self.annotations["Annotation_Status"].astype(str) == "VALID")
        ]
        if matches.empty:
            return SignLookupResult(
                False,
                "",
                (),
                (),
                "Unsupported phrase: no exact valid corpus annotation was found.",
            )

        first = matches.iloc[0]
        gloss = tuple(
            token for token in str(first["Sign_Gloss"]).strip().split() if token
        )
        video_paths = tuple(
            dict.fromkeys(
                Path(str(value))
                for value in matches["Relative_Video_Path"].dropna().head(5)
                if (PROJECT_ROOT / str(value)).is_file()
            )
        )
        return SignLookupResult(
            True,
            query,
            gloss,
            video_paths,
            "Exact match found in existing ISL-CSLRT annotations.",
        )
