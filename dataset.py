import json
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "modelnet40_ply_hdf5_2048"


def load_split(split):
    arrays, labels = [], []
    for path in sorted(DATA.glob(f"ply_data_{split}*.h5")):
        with h5py.File(path, "r") as handle:
            arrays.append(handle["data"][:].astype(np.float32))
            labels.append(handle["label"][:].reshape(-1).astype(np.int64))
    if not arrays:
        raise FileNotFoundError(f"Missing {split} HDF5 files under {DATA}")
    return np.concatenate(arrays), np.concatenate(labels)


def stratified_split(labels, seed=42, fraction=0.15):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for category in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == category))
        size = max(1, round(len(indices) * fraction))
        validation.extend(indices[:size])
        train.extend(indices[size:])
    return np.array(sorted(train)), np.array(sorted(validation))
