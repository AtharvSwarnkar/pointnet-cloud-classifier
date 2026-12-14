"""Verify ModelNet40 HDF5 arrays and export a labeled sample as ASCII PLY."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "modelnet40_ply_hdf5_2048"
ARCHIVE = ROOT / "data" / "modelnet40_ply_hdf5_2048.zip"
EXPECTED_SHA256 = "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7"


def inspect():
    with ARCHIVE.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha256 != EXPECTED_SHA256:
        raise ValueError("Archive SHA256 differs from the published mirror checksum")
    classes = DATA.joinpath("shape_names.txt").read_text().splitlines()
    if len(classes) != 40 or len(set(classes)) != 40:
        raise ValueError("Expected 40 distinct class names")
    report = {
        "dataset": "ModelNet40, PointNet HDF5 edition",
        "source": "https://huggingface.co/datasets/Msun/modelnet40/blob/main/modelnet40_ply_hdf5_2048.zip",
        "archive_bytes": ARCHIVE.stat().st_size,
        "sha256": sha256,
        "classes": classes,
        "splits": {},
    }
    # This PointNet HDF5 archive has 9,840 train objects; the original mesh
    # benchmark is commonly described as having 9,843 training objects.
    for split, expected in (("train", 9840), ("test", 2468)):
        counts = np.zeros(40, dtype=np.int64)
        shards = []
        for path in sorted(DATA.glob(f"ply_data_{split}*.h5")):
            with h5py.File(path, "r") as handle:
                points = handle["data"][:]
                labels = handle["label"][:].reshape(-1)
                if points.shape != (len(labels), 2048, 3):
                    raise ValueError(f"Unexpected point shape in {path.name}")
                if not np.isfinite(points).all():
                    raise ValueError(f"Nonfinite coordinates in {path.name}")
                if not ((labels >= 0) & (labels < 40)).all():
                    raise ValueError(f"Invalid labels in {path.name}")
                counts += np.bincount(labels.astype(int), minlength=40)
                shards.append({"file": path.name, "points_shape": list(points.shape),
                               "labels_shape": list(handle["label"].shape),
                               "keys": list(handle.keys())})
                if split == "test" and len(shards) == 1:
                    sample = points[0]
                    name = classes[int(labels[0])]
                    output = ROOT / "samples"
                    output.mkdir(exist_ok=True)
                    with (output / f"test_sample_{name}.ply").open("w") as stream:
                        stream.write("ply\nformat ascii 1.0\n")
                        stream.write(f"comment Ground truth: {name}; not a model prediction\n")
                        stream.write(f"element vertex {len(sample)}\n")
                        stream.write("property float x\nproperty float y\nproperty float z\nend_header\n")
                        np.savetxt(stream, sample, fmt="%.7f")
        if int(counts.sum()) != expected:
            raise ValueError(f"Expected {expected} {split} samples, found {counts.sum()}")
        report["splits"][split] = {
            "samples": int(counts.sum()), "shards": shards,
            "class_counts": dict(zip(classes, map(int, counts))),
        }
    (ROOT / "dataset_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"sha256": sha256, "classes": len(classes),
                      "train": report["splits"]["train"]["samples"],
                      "test": report["splits"]["test"]["samples"]}, indent=2))


if __name__ == "__main__":
    inspect()
