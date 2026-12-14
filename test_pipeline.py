"""Functional checks for file upload, preprocessing, and checkpoint inference."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cloud_io import clean_points, preprocess, read_cloud, write_ply
from dataset import stratified_split
from model import PointNet
from predict import CHECKPOINT, Predictor


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(5).normal(size=(256, 3)).astype(np.float32)

    def test_binary_ply_and_numpy_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cloud.ply"
            write_ply(path, self.points)
            np.testing.assert_array_equal(read_cloud(path.read_bytes(), path.name), self.points)
        stream = io.BytesIO()
        np.save(stream, self.points)
        np.testing.assert_array_equal(read_cloud(stream.getvalue(), "cloud.npy"), self.points)

    def test_ascii_pcd_field_order_and_invalid_input(self):
        lines = "\n".join(f"{z} {x} {y}" for x, y, z in self.points)
        data = ("VERSION .7\nFIELDS z x y\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                "WIDTH 256\nHEIGHT 1\nPOINTS 256\nDATA ascii\n" + lines).encode()
        np.testing.assert_allclose(read_cloud(data, "test.pcd"), self.points)
        for cloud in [np.ones((32, 3)), np.zeros((2, 3)), np.ones((30, 2))]:
            with self.assertRaises(ValueError):
                clean_points(cloud)
        with self.assertRaises(ValueError):
            read_cloud(b"not an object", "bad.exe")

    def test_preprocessing_translation_scale_and_repeatability(self):
        baseline = preprocess(self.points)
        np.testing.assert_allclose(preprocess(self.points * 4 + 10), baseline, atol=2e-6)
        np.testing.assert_array_equal(preprocess(self.points), baseline)
        self.assertEqual(baseline.shape, (1024, 3))

    def test_split_has_no_object_overlap_and_all_classes(self):
        labels = np.repeat(np.arange(40), 20)
        train, validation = stratified_split(labels)
        self.assertEqual(len(set(train) & set(validation)), 0)
        self.assertEqual(len(train) + len(validation), len(labels))
        self.assertEqual(len(np.unique(labels[validation])), 40)

    def test_pointnet_permutation_invariance(self):
        torch.set_num_threads(2)
        model = PointNet().eval()
        points = torch.from_numpy(self.points)[None]
        with torch.inference_mode():
            original = model(points)[0]
            shuffled = model(points[:, torch.randperm(256)])[0]
        torch.testing.assert_close(original, shuffled, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(CHECKPOINT.exists(), "Training checkpoint not yet available")
    def test_trained_checkpoint_inference(self):
        result = Predictor().predict(self.points)
        self.assertIn(result["predicted_class"], [r["class"] for r in result["top_predictions"]])
        self.assertTrue(0 <= result["model_score"] <= 1)
        self.assertEqual(result["sampled_points"], 1024)


if __name__ == "__main__":
    unittest.main()
