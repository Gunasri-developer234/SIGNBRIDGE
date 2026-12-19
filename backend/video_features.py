from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


FRAME_COUNT = 32
FEATURE_COUNT = 261
IMAGE_SIZE = 256
TARGET_FPS = 5
MAX_SAMPLED_FRAMES = 32


def resize_with_padding(frame: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Video frame has invalid dimensions.")

    scale = min(size / width, size / height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas


def resample_sequence(sequence: np.ndarray) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"Expected a sequence shaped (frames, {FEATURE_COUNT}); "
            f"received {sequence.shape}."
        )
    if len(sequence) == 0:
        raise ValueError("Cannot resample an empty landmark sequence.")
    if len(sequence) == FRAME_COUNT:
        return np.ascontiguousarray(sequence, dtype=np.float32)

    old_positions = np.linspace(0.0, 1.0, len(sequence))
    new_positions = np.linspace(0.0, 1.0, FRAME_COUNT)
    output = np.zeros((FRAME_COUNT, FEATURE_COUNT), dtype=np.float32)
    output[:, :258] = np.column_stack(
        [
            np.interp(new_positions, old_positions, sequence[:, index])
            for index in range(258)
        ]
    )
    nearest = np.rint(new_positions * (len(sequence) - 1)).astype(int)
    output[:, 258:261] = sequence[nearest, 258:261]
    return output


class MediaPipeVideoFeatureExtractor:
    """Extract the same 261 normalized pose/hand features for train and inference."""

    def __init__(self, jpeg_quality: int | None = None):
        if jpeg_quality is not None and not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100.")
        self._jpeg_quality = jpeg_quality
        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
        )

    def close(self) -> None:
        self._holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _frame_features(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._holistic.process(rgb)

        pose = np.zeros((33, 4), dtype=np.float32)
        if result.pose_landmarks is not None:
            pose = np.asarray(
                [
                    (
                        landmark.x,
                        landmark.y,
                        landmark.z,
                        getattr(landmark, "visibility", 0.0),
                    )
                    for landmark in result.pose_landmarks.landmark
                ],
                dtype=np.float32,
            )

        pose_features = np.zeros((33, 4), dtype=np.float32)
        left_shoulder = pose[11, :3]
        right_shoulder = pose[12, :3]
        if (
            result.pose_landmarks is not None
            and np.isfinite(left_shoulder).all()
            and np.isfinite(right_shoulder).all()
        ):
            center = (left_shoulder + right_shoulder) / 2.0
            shoulder_width = float(
                np.linalg.norm(left_shoulder[:2] - right_shoulder[:2])
            )
            if np.isfinite(shoulder_width) and shoulder_width >= 1e-6:
                coordinates = pose[:, :3]
                valid_coordinates = np.isfinite(coordinates).all(axis=1)
                pose_features[valid_coordinates, :3] = (
                    coordinates[valid_coordinates] - center
                ) / shoulder_width
                visibility = pose[:, 3]
                valid_visibility = np.isfinite(visibility)
                pose_features[valid_visibility, 3] = np.clip(
                    visibility[valid_visibility], 0.0, 1.0
                )

        hand_features = []
        hands = (result.left_hand_landmarks, result.right_hand_landmarks)
        for landmarks in hands:
            hand = np.zeros((21, 3), dtype=np.float32)
            if landmarks is not None:
                coordinates = np.asarray(
                    [(point.x, point.y, point.z) for point in landmarks.landmark],
                    dtype=np.float32,
                )
                if len(coordinates) == 21 and np.isfinite(coordinates[0]).all():
                    valid = np.isfinite(coordinates).all(axis=1)
                    hand[valid] = coordinates[valid] - coordinates[0]
            hand_features.append(hand)

        detection = np.asarray(
            [
                result.pose_landmarks is not None,
                result.left_hand_landmarks is not None,
                result.right_hand_landmarks is not None,
            ],
            dtype=np.float32,
        )
        features = np.concatenate(
            (
                pose_features.reshape(-1),
                hand_features[0].reshape(-1),
                hand_features[1].reshape(-1),
                detection,
            )
        )
        if features.shape != (FEATURE_COUNT,) or not np.isfinite(features).all():
            raise RuntimeError("Landmark feature extraction produced invalid values.")
        return features

    def extract(self, video_path: str | Path) -> np.ndarray:
        path = Path(video_path)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")

        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
                raise ValueError(f"Video has invalid FPS or frame count: {path}")

            interval = max(1, round(fps / TARGET_FPS))
            candidate_indices = np.arange(0, frame_count, interval, dtype=int)
            if len(candidate_indices) > MAX_SAMPLED_FRAMES:
                selected_positions = np.linspace(
                    0, len(candidate_indices) - 1, MAX_SAMPLED_FRAMES, dtype=int
                )
                candidate_indices = candidate_indices[selected_positions]
            selected = set(int(index) for index in candidate_indices)

            features = []
            frame_index = 0
            while frame_index <= int(candidate_indices[-1]):
                success, frame = capture.read()
                if not success:
                    raise ValueError(
                        f"Unable to read sampled frame {frame_index} from {path}"
                    )
                if frame_index in selected:
                    processed_frame = resize_with_padding(frame)
                    if self._jpeg_quality is not None:
                        encoded_ok, encoded = cv2.imencode(
                            ".jpg",
                            processed_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality],
                        )
                        if not encoded_ok:
                            raise RuntimeError(
                                f"Unable to encode sampled frame from {path}"
                            )
                        processed_frame = cv2.imdecode(
                            encoded, cv2.IMREAD_COLOR
                        )
                        if processed_frame is None:
                            raise RuntimeError(
                                f"Unable to decode sampled frame from {path}"
                            )
                    features.append(
                        self._frame_features(processed_frame)
                    )
                frame_index += 1
        finally:
            capture.release()

        if not features:
            raise ValueError(f"No sampled frames were extracted from {path}")
        return resample_sequence(np.asarray(features, dtype=np.float32))
