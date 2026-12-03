"""Re-score the frozen YOLO predictions with the paper's COCO settings."""
from collections import defaultdict
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
from statistics import mean, stdev

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = Path(__file__).resolve().parent / "data"
CLASSES = range(25)


def taxa(rows):
    return {ann["class_id"] for row in rows for ann in row["annotations"]}


def coco_scores(rows, export):
    images, annotations, detections = [], [], []
    for image_id, row in enumerate(rows, 1):
        width, height = row["width"], row["height"]
        images.append({"id": image_id, "width": width, "height": height})
        for item in row["annotations"]:
            x, y, w, h = item["bbox"]
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                    category_id=item["class_id"] + 1, bbox=[x, y, w, h],
                                    area=w * h, iscrowd=0))
        for cls, cx, cy, w, h, confidence in export.get(row["sha256"], []):
            left, top = max(0, (cx - w / 2) * width), max(0, (cy - h / 2) * height)
            right = min(width, (cx + w / 2) * width)
            bottom = min(height, (cy + h / 2) * height)
            if right > left and bottom > top:
                detections.append(dict(image_id=image_id, category_id=int(cls) + 1,
                                       bbox=[left, top, right - left, bottom - top],
                                       score=confidence))
    with redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = dict(info={}, images=images, annotations=annotations,
                             categories=[dict(id=i + 1, name=str(i)) for i in CLASSES])
        truth.createIndex()
        scored = COCOeval(truth, truth.loadRes(detections), "bbox")
        scored.evaluate()
        scored.accumulate()
    result = {}
    for cls in CLASSES:
        precision = scored.eval["precision"][:, :, cls, 0, 2]
        valid = precision[precision >= 0]
        if valid.size:
            result[cls] = float(valid.mean())
    return result


def main():
    with gzip.open(DATA / "detector_inputs.json.gz", "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    test = {key: [row for row in rows if row["split"] == "test"]
            for key, rows in bundle["datasets"].items()}
    exports = bundle["prediction_exports"]
    full_taxa = taxa(test["fair"]) & taxa(test["source"])
    common = {r["sha256"] for r in test["fair"]} & {r["sha256"] for r in test["source"]}
    paired = {key: [r for r in test[key] if r["sha256"] in common] for key in ("fair", "source")}
    paired_taxa = taxa(paired["fair"])
    assert len(common) == 57 and sum(len(r["annotations"]) for r in paired["fair"]) == 263
    assert len(full_taxa) == 24 and len(paired_taxa) == 20
    expected = json.loads((DATA / "protocol_results.json").read_text("utf-8"))
    verified = defaultdict(dict)
    for row in sorted(expected["individual_results"], key=lambda r: r["panel"]):
        condition, panel, model, seed = (row[k] for k in ("condition", "panel", "model", "seed"))
        if panel not in ("paired", "full", "full_same20"):
            raise ValueError(f"Unknown evaluation panel {panel}")
        run = f"{condition}-{model}-s{seed}"
        panel_key = "paired" if panel == "paired" else "full"
        if (run, panel_key) not in verified:
            subset = paired[condition] if panel_key == "paired" else test[condition]
            verified[run, panel_key] = coco_scores(subset, exports[run])
        values = verified[run, panel_key]
        class_ids = full_taxa if panel == "full" else paired_taxa
        score = mean(values[k] for k in class_ids) * 100
        assert abs(score - row["AP_percent"]) < 1e-8, (run, panel, score, row["AP_percent"])
        print(f"{run:22} {panel:12} {score:8.4f}", flush=True)

    exposure = json.loads((DATA / "exposure_results.json").read_text("utf-8"))
    for expected_fold in exposure["folds"]:
        fold = expected_fold["fold"]
        values = {}
        for arm in ("donor", "target"):
            run = f"{fold}-{arm}"
            values[arm] = coco_scores(test[run], exports[run])
        for scope, classes in bundle["exposure_support"][fold].items():
            gain = 100 * (mean(values["target"][k] for k in classes) -
                          mean(values["donor"][k] for k in classes))
            target = expected_fold["target_minus_donor_pp"][scope]
            assert abs(gain - target) < 1e-8, (fold, scope, gain, target)
            print(f"{fold} {scope:16} {gain:+.4f} pp", flush=True)


if __name__ == "__main__":
    main()
