"""Recompute the paper's field agreement counts from frozen categorical records."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parent / "data"
FIELDS = {"shape", "chambers", "arrangement", "aperture", "ornament"}


def agrees(prediction, reference):
    return prediction is not None and all(
        k in prediction and prediction[k] == v for k, v in reference.items()
    )


def cascade_results():
    records = defaultdict(list)
    with gzip.open(DATA / "cascade_options.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records[row["protocol"]].append(row)
    for protocol, rows in records.items():
        eligible = [r for r in rows if FIELDS <= r["reference"].keys()]
        print(protocol, "whole records (eligible, annotated crop, joint):",
              len(eligible), sum(agrees(r["annotation_crop"], r["reference"]) for r in eligible),
              sum(agrees(r["prediction_crop"], r["reference"]) for r in eligible))
    totals = dict.fromkeys(("eligible", "annotated_crop", "missed", "wrong_taxon", "crop_net", "joint"), 0)
    for row in records["source-disjoint"]:
        if "chambers" not in row["reference"]:
            continue
        reference = {"chambers": row["reference"]["chambers"]}
        before = agrees(row["annotation_crop"], reference)
        after = agrees(row["prediction_crop"], reference)
        totals["eligible"] += 1
        totals["annotated_crop"] += before
        totals["joint"] += after
        if row["status"] == "correct_taxon":
            totals["crop_net"] += before - after
        else:
            totals[row["status"]] += before
    assert totals["annotated_crop"] - totals["missed"] - totals["wrong_taxon"] - totals["crop_net"] == totals["joint"]
    print("Source-disjoint chamber-count attribution:", totals)


def ap_results():
    evidence = json.loads((DATA / "protocol_results.json").read_text(encoding="utf-8"))
    scores = {(r["model"], r["panel"], r["condition"], r["seed"]): r["AP_percent"]
              for r in evidence["individual_results"]}
    for model in ("yolov9e", "v7x"):
        for panel in ("full", "paired"):
            gaps = [scores[model, panel, "fair", seed] - scores[model, panel, "source", seed]
                    for seed in (18, 19, 20)]
            print(f"{model} {panel}: {mean(gaps):.2f} +/- {stdev(gaps):.2f} pp")
    exposure = json.loads((DATA / "exposure_results.json").read_text(encoding="utf-8"))
    gains = [row["target_minus_donor_pp"]["study_common18"] for row in exposure["folds"] if row["scope"] == "primary"]
    print("Fixed-budget mean gain on common 18 taxa:", f"{mean(gains):.2f} pp")


if __name__ == "__main__":
    ap_results()
    cascade_results()
