import unittest

import numpy as np

from features import extract_features, predict_digit


class AudioInputTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(3200, dtype=np.float32) / 16000
        self.samples = np.sin(2 * np.pi * 220 * t)

    def test_sample_first_stereo_matches_the_same_mono_signal(self):
        stereo = np.column_stack((self.samples, self.samples))
        actual = extract_features(stereo, 16000)
        self.assertEqual(actual.shape, (300,))
        np.testing.assert_allclose(actual, extract_features(self.samples, 16000))

    def test_short_clip_yields_finite_features(self):
        features = extract_features(self.samples[:500], 16000)
        self.assertTrue(np.isfinite(features).all())

    def test_prediction_uses_training_feature_width(self):
        class Model:
            n_features_in_ = 12 * 15

            def predict(self, rows):
                self.rows = rows
                return [3]

        model = Model()
        self.assertEqual(predict_digit(model, self.samples, 16000), 3)
        self.assertEqual(model.rows.shape, (1, 180))


if __name__ == "__main__":
    unittest.main()
