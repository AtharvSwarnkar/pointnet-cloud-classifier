"""Export every training/test object into the separate POINT_CLOUDS folder."""
import csv
from cloud_io import CLOUDS, write_ply
from dataset import DATA, load_split


def main():
    classes = DATA.joinpath("shape_names.txt").read_text().splitlines()
    CLOUDS.mkdir(exist_ok=True)
    (CLOUDS / "uploads").mkdir(exist_ok=True)
    with (CLOUDS / "index.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "split", "object_index", "ground_truth", "points"])
        for split in ("train", "test"):
            points, labels = load_split(split)
            for index, (cloud, label) in enumerate(zip(points, labels)):
                name = classes[int(label)]
                path = CLOUDS / "modelnet40" / split / name / f"{name}_{index:05d}.ply"
                if not path.exists():
                    write_ply(path, cloud)
                writer.writerow([path.relative_to(CLOUDS).as_posix(), split, index, name, len(cloud)])
            print(f"Exported {len(points)} {split} clouds", flush=True)
    (CLOUDS / "README.txt").write_text(
        "POINT CLOUD FILES\n\n"
        "modelnet40/train/<class>/: 9,840 individual binary PLY objects.\n"
        "modelnet40/test/<class>/: 2,468 held-out test objects for upload demos.\n"
        "uploads/: original files uploaded through the local interface.\n"
        "index.csv: exact source split, array index and ground-truth category.\n\n"
        "Folder names are dataset ground truth, not model predictions.\n"
        "Source: https://github.com/charlesq34/pointnet (ModelNet40 HDF5 edition).\n"
        "Keep original dataset attribution/terms when redistributing.\n")
    print(CLOUDS, flush=True)


if __name__ == "__main__":
    main()
