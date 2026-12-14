"""Export the bundled PointNet to ONNX and compare logits with PyTorch."""
import hashlib
import json
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from cloud_io import ROOT, preprocess
from predict import Predictor


class WebModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, points):
        return self.model(points)[0]


def main():
    predictor = Predictor(ROOT / "models" / "pointnet_modelnet40.pt")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    model = WebModel(predictor.model).eval()
    output = ROOT / "docs" / "assets"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "pointnet.onnx"
    torch.onnx.export(model, torch.zeros(1, 1024, 3), target,
                      input_names=["points"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(target))
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    errors = []
    rng = np.random.default_rng(42)
    for _ in range(5):
        points = preprocess(rng.normal(size=(2048, 3)).astype(np.float32))[None]
        with torch.inference_mode():
            expected = model(torch.from_numpy(points)).numpy()
        actual = session.run(None, {"points": points})[0]
        np.testing.assert_allclose(actual, expected, atol=0.0001, rtol=0.0001)
        errors.append(float(np.abs(actual - expected).max()))
    metadata = {
        "classes": predictor.checkpoint["classes"], "points": 1024,
        "test_accuracy": metrics["test_accuracy"], "test_samples": metrics["test_samples"],
        "sample_indices_2048": np.random.default_rng(0).choice(2048, 1024, replace=False).tolist(),
        "onnx_sha256": hashlib.file_digest(target.open("rb"), "sha256").hexdigest(),
        "maximum_export_logit_error": max(errors),
        "checkpoint_epoch": predictor.checkpoint["epoch"],
    }
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"onnx_bytes": target.stat().st_size, "maximum_logit_error": max(errors)}))


if __name__ == "__main__":
    main()
