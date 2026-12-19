import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from backend.models import (
    CSLRTBiLSTMClassifier,
    TemporalGRUClassifier,
    TemporalStatisticsClassifier,
)
from backend.video_features import MediaPipeVideoFeatureExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AMRITA_POINTER = (
    PROJECT_ROOT / "models" / "saved_models" / "amrita_isolated_latest.json"
)
CSLRT_CHECKPOINT = PROJECT_ROOT / "models" / "saved_models" / "signbridge_bilstm.pth"


@dataclass(frozen=True)
class VideoPrediction:
    label: str
    score: float
    detected_frame_ratio: float
    inference_seconds: float


class AmritaVideoPredictor:
    def __init__(self):
        if not AMRITA_POINTER.exists():
            raise FileNotFoundError(
                "No Amrita isolated-sign model is registered. "
                "Run preprocessing/prepare_amrita_sequences.py and "
                "models/training/train_amrita_isolated.py first."
            )
        pointer = json.loads(AMRITA_POINTER.read_text(encoding="utf-8"))
        checkpoint_path = PROJECT_ROOT / pointer["checkpoint"]
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        self.classes = checkpoint["classes"]
        if checkpoint.get("dataset") != "Amrita SLR":
            raise ValueError("Selected checkpoint is not an Amrita SLR model.")
        if checkpoint.get("input_size") != 261:
            raise ValueError("Amrita checkpoint feature dimension is incompatible.")
        architecture = checkpoint["architecture"]
        if architecture == "GRU":
            self.model = TemporalGRUClassifier(
                input_size=checkpoint["input_size"],
                hidden_size=checkpoint["hidden_size"],
                num_classes=checkpoint["num_classes"],
                dropout=checkpoint["dropout"],
            )
        elif architecture == "Temporal statistics":
            self.model = TemporalStatisticsClassifier(
                input_size=checkpoint["input_size"],
                hidden_size=checkpoint["hidden_size"],
                num_classes=checkpoint["num_classes"],
                dropout=checkpoint["dropout"],
            )
        else:
            raise ValueError(f"Unsupported Amrita architecture: {architecture}")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, video_path: str | Path) -> VideoPrediction:
        start = time.perf_counter()
        with MediaPipeVideoFeatureExtractor() as extractor:
            sequence = extractor.extract(video_path)
        detected_ratio = float((sequence[:, 258:261].sum(axis=1) > 0).mean())
        tensor = torch.from_numpy(sequence).unsqueeze(0)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        class_index = int(probabilities.argmax().item())
        return VideoPrediction(
            label=str(self.classes[class_index]),
            score=float(probabilities[class_index].item()),
            detected_frame_ratio=detected_ratio,
            inference_seconds=time.perf_counter() - start,
        )


class CSLRTVideoPredictor:
    def __init__(self):
        if not CSLRT_CHECKPOINT.exists():
            raise FileNotFoundError(f"ISL-CSLRT checkpoint not found: {CSLRT_CHECKPOINT}")
        checkpoint = torch.load(
            CSLRT_CHECKPOINT,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("input_size") != 261:
            raise ValueError("ISL-CSLRT checkpoint feature dimension is incompatible.")
        self.classes = checkpoint["classes"]
        self.model = CSLRTBiLSTMClassifier(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            num_classes=checkpoint["num_classes"],
            dropout=checkpoint["dropout"],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, video_path: str | Path) -> VideoPrediction:
        start = time.perf_counter()
        with MediaPipeVideoFeatureExtractor(jpeg_quality=85) as extractor:
            sequence = extractor.extract(video_path)
        detected_ratio = float((sequence[:, 258:261].sum(axis=1) > 0).mean())
        with torch.inference_mode():
            probabilities = torch.softmax(
                self.model(torch.from_numpy(sequence).unsqueeze(0)),
                dim=1,
            )[0]
        class_index = int(probabilities.argmax().item())
        return VideoPrediction(
            label=str(self.classes[class_index]),
            score=float(probabilities[class_index].item()),
            detected_frame_ratio=detected_ratio,
            inference_seconds=time.perf_counter() - start,
        )
