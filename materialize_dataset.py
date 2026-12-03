"""Build a YOLO dataset from the public archive and a frozen allocation."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"


def load_bundle():
    with gzip.open(DATA / "detector_inputs.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


def check_allocations(datasets):
    fair, source = datasets["fair"], datasets["source"]
    assert {row["sha256"] for row in fair} == {row["sha256"] for row in source}
    assert len(fair) == 2919
    for name, rows in datasets.items():
        counts = Counter(row["split"] for row in rows)
        box_counts = Counter()
        for row in rows:
            box_counts[row["split"]] += len(row["annotations"])
        assert len({row["sha256"] for row in rows}) == len(rows), name
        print(name, "images", dict(sorted(counts.items())), "boxes", dict(sorted(box_counts.items())))
    groups = {}
    for row in source:
        partition = groups.setdefault(row["holdout_group"], row["split"])
        assert partition == row["split"]
    for fold in "ABCD":
        donor = datasets[f"{fold}-donor"]
        target = datasets[f"{fold}-target"]
        for split in ("val", "test"):
            assert [row["sha256"] for row in donor if row["split"] == split] == [
                row["sha256"] for row in target if row["split"] == split
            ]
        a, b = [[row for row in rows if row["split"] == "train"] for rows in (donor, target)]
        assert len(a) == len(b) == 1600
        assert sum(len(row["annotations"]) for row in a) == sum(len(row["annotations"]) for row in b)


def label_lines(row):
    width, height = row["width"], row["height"]
    for ann in row["annotations"]:
        x, y, w, h = ann["bbox"]
        yield f'{ann["class_id"]} {(x + w / 2) / width:.10f} {(y + h / 2) / height:.10f} {w / width:.10f} {h / height:.10f}'


def build(rows, archive, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    with ZipFile(archive) as source:
        for row in rows:
            pixels = source.read(row["source_zip_member"])
            assert hashlib.sha256(pixels).hexdigest() == row["sha256"]
            split = destination / row["split"]
            for name in ("images", "labels"):
                (split / name).mkdir(parents=True, exist_ok=True)
            (split / "images" / (row["sha256"] + ".jpg")).write_bytes(pixels)
            labels = list(label_lines(row))
            (split / "labels" / (row["sha256"] + ".txt")).write_text(
                "\n".join(labels) + ("\n" if labels else ""), encoding="ascii")
    classes = json.loads((DATA / "class_names.json").read_text("utf-8"))
    output = {
        "path": destination.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": classes,
    }
    (destination / "dataset.yaml").write_text(
        "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in output.items()) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--split", choices=("fair", "source", *(f"{f}-{a}" for f in "ABCD" for a in ("donor", "target"))))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    datasets = load_bundle()["datasets"]
    if args.archive or args.split or args.output:
        if not (args.archive and args.split and args.output):
            parser.error("provide --archive, --split, and --output together")
        build(datasets[args.split], args.archive, args.output)
    else:
        check_allocations(datasets)
