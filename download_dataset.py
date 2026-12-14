"""Download and verify ModelNet40; data is intentionally excluded from Git."""
import hashlib
import shutil
import urllib.request
import zipfile

from inspect_dataset import ARCHIVE, EXPECTED_SHA256, inspect

URL = "https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        partial = ARCHIVE.with_suffix(".zip.partial")
        print("Downloading approximately 435 MB of ModelNet40 point clouds...", flush=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "PointNet-PoC/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if digest(partial) != EXPECTED_SHA256:
            raise ValueError("Download checksum mismatch; the partial archive was not extracted.")
        partial.replace(ARCHIVE)
    elif digest(ARCHIVE) != EXPECTED_SHA256:
        raise ValueError("Existing archive checksum mismatch; move it aside before retrying.")
    destination = ARCHIVE.parent.resolve()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise ValueError("Archive entry points outside the dataset folder.")
        archive.extractall(destination)
    inspect()
    print("Dataset ready. Run export_clouds.py to create individual PLY files.")


if __name__ == "__main__":
    main()
