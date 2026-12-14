import argparse
import json
from pathlib import Path
import numpy as np
import torch

from cloud_io import ROOT, preprocess, read_cloud
from model import PointNet

TRAINED_CHECKPOINT = ROOT / "runs" / "pointnet" / "best.pt"
CHECKPOINT = TRAINED_CHECKPOINT if TRAINED_CHECKPOINT.exists() else ROOT / "models" / "pointnet_modelnet40.pt"


class Predictor:
    def __init__(self, checkpoint=CHECKPOINT):
        torch.set_num_threads(2)
        self.checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = PointNet(len(self.checkpoint["classes"]))
        self.model.load_state_dict(self.checkpoint["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, points):
        sample = preprocess(points, self.checkpoint["points"])
        logits, _ = self.model(torch.from_numpy(sample)[None])
        probabilities = logits.softmax(1)[0].numpy()
        indices = np.argsort(probabilities)[::-1][:5]
        return {"predicted_class": self.checkpoint["classes"][int(indices[0])],
                "model_score": float(probabilities[indices[0]]),
                "top_predictions": [{"class": self.checkpoint["classes"][int(i)],
                                     "score": float(probabilities[i])} for i in indices],
                "input_points": len(points), "sampled_points": len(sample),
                "checkpoint_epoch": self.checkpoint["epoch"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cloud", type=Path)
    args = parser.parse_args()
    cloud = read_cloud(args.cloud.read_bytes(), args.cloud.name)
    print(json.dumps(Predictor().predict(cloud), indent=2))
