import unittest

import numpy as np

from backend.video_features import FEATURE_COUNT, FRAME_COUNT, resample_sequence
from backend.text_to_sign import TextToSignLookup


class VideoFeatureTests(unittest.TestCase):
    def test_resampling_preserves_shape_and_binary_detection_flags(self):
        source = np.zeros((7, FEATURE_COUNT), dtype=np.float32)
        source[:, 0] = np.arange(7, dtype=np.float32)
        source[::2, 258] = 1.0

        result = resample_sequence(source)

        self.assertEqual(result.shape, (FRAME_COUNT, FEATURE_COUNT))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(set(np.unique(result[:, 258])).issubset({0.0, 1.0}))

    def test_resampling_rejects_empty_sequences(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            resample_sequence(np.empty((0, FEATURE_COUNT), dtype=np.float32))


class TextLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = TextToSignLookup()

    def test_exact_annotated_phrase_returns_gloss(self):
        result = self.lookup.lookup("  ARE YOU FREE TODAY  ")

        self.assertTrue(result.supported)
        self.assertEqual(result.gloss_sequence, ("YOU", "FREE", "TODAY"))

    def test_unsupported_phrase_is_not_generated(self):
        result = self.lookup.lookup("invented phrase outside the corpus")

        self.assertFalse(result.supported)
        self.assertEqual(result.gloss_sequence, ())
        self.assertFalse(result.video_paths)


if __name__ == "__main__":
    unittest.main()
