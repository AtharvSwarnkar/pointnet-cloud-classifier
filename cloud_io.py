"""Point-cloud parsing and shared preprocessing. Never loads pickled arrays."""
import io
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parent
CLOUDS = ROOT.parent / "POINT_CLOUDS"


def clean_points(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("Expected an N x 3 array of XYZ coordinates (extra columns are ignored).")
    points = np.asarray(points[:, :3], dtype=np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 16:
        raise ValueError("The cloud needs at least 16 finite XYZ points.")
    if len(points) > 2_000_000:
        raise ValueError("Please reduce the cloud to fewer than 2 million points.")
    if np.linalg.norm(points.astype(np.float64) - points.mean(axis=0, dtype=np.float64), axis=1).max() < 1e-10:
        raise ValueError("All points occupy the same position; a 3D shape is required.")
    return points


def read_cloud(payload, name):
    extension = Path(name).suffix.lower()
    buffer = io.BytesIO(payload)
    if extension == ".ply":
        vertex = PlyData.read(buffer)["vertex"]
        points = np.column_stack([vertex[axis] for axis in "xyz"])
    elif extension == ".npy":
        points = np.load(buffer, allow_pickle=False)
    elif extension == ".npz":
        with np.load(buffer, allow_pickle=False) as arrays:
            key = next((k for k in ("points", "xyz", "data") if k in arrays), None)
            if key is None:
                raise ValueError("NPZ must contain an array named points, xyz or data.")
            points = arrays[key]
    elif extension == ".pcd":
        # Supports ASCII PCD; binary/compressed PCD should be exported as PLY.
        lines = payload.decode("utf-8-sig").splitlines()
        fields = None
        start = None
        for i, line in enumerate(lines):
            words = line.split()
            if not words or words[0].startswith("#"):
                continue
            if words[0].upper() == "FIELDS":
                fields = words[1:]
            if words[0].upper() == "COUNT" and any(int(v) != 1 for v in words[1:]):
                raise ValueError("PCD fields with COUNT > 1 are unsupported; export as PLY.")
            if words[0].upper() == "DATA":
                if words[1].lower() != "ascii":
                    raise ValueError("Binary PCD is unsupported. Export as binary or ASCII PLY.")
                start = i + 1
                break
        if fields is None or start is None or not all(a in fields for a in "xyz"):
            raise ValueError("PCD header must declare x, y, z fields and DATA ascii.")
        array = np.loadtxt(io.StringIO("\n".join(lines[start:])), ndmin=2)
        points = array[:, [fields.index(a) for a in "xyz"]]
    elif extension in (".xyz", ".txt", ".csv"):
        points = np.loadtxt(buffer, delimiter="," if extension == ".csv" else None, ndmin=2)
    else:
        raise ValueError("Use PLY, ASCII PCD, XYZ, TXT, CSV, NPY or NPZ.")
    return clean_points(points)


def preprocess(points, count=1024):
    points = clean_points(points)
    # Center all available points before selecting the fixed inference subset.
    centered = points.astype(np.float64) - points.mean(axis=0, dtype=np.float64)
    normalized = (centered / np.linalg.norm(centered, axis=1).max()).astype(np.float32)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(points), count, replace=len(points) < count)
    return normalized[indices]


def write_ply(path, points):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    for i, axis in enumerate("xyz"):
        vertices[axis] = points[:, i]
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(path))
