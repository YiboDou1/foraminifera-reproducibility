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
    expected = json.loads((DATA / "cascade_reference_totals.json").read_text("utf-8"))
    for protocol, fields in expected["checks"].items():
        for field, archived in fields.items():
            eligible = [row for row in records[protocol] if field in row["reference"]]
            unmatched_proposals = expected["unmatched"][protocol]
            matched = [row for row in eligible if row["status"] != "missed"]
            correct = [row for row in eligible if row["status"] == "correct_taxon"]

            def field_agreement(row, crop):
                return agrees(row[crop], {field: row["reference"][field]})

            annotated_success = [row for row in eligible if field_agreement(row, "annotation_crop")]
            joint = sum(field_agreement(row, "prediction_crop") for row in correct)
            computed = {
                "eligible_reference": len(eligible),
                "eligible_proposals": len(matched) + unmatched_proposals,
                "unmatched_proposals": unmatched_proposals,
                "jointly_correct": joint,
                "matched_correct_taxon_n": len(correct),
                "gt10_correct": len(annotated_success),
                "gt10_correct_lost_to_unmatched": sum(r["status"] == "missed" for r in annotated_success),
                "gt10_correct_lost_to_wrong_taxon": sum(r["status"] == "wrong_taxon" for r in annotated_success),
                "paired_correct_loss": sum(field_agreement(r, "annotation_crop") for r in correct) - joint,
            }
            for key, actual in computed.items():
                assert actual == archived[key], (protocol, field, key, actual, archived[key])
            print(protocol, field, "counts verified")
            if protocol == "source-disjoint" and field == "chambers":
                totals = {
                    "eligible": len(eligible), "annotated_crop": len(annotated_success),
                    "missed": computed["gt10_correct_lost_to_unmatched"],
                    "wrong_taxon": computed["gt10_correct_lost_to_wrong_taxon"],
                    "crop_net": computed["paired_correct_loss"], "joint": joint,
                }
    assert totals["annotated_crop"] - totals["missed"] - totals["wrong_taxon"] - totals["crop_net"] == totals["joint"]
    print("Source-disjoint chamber-count attribution:", totals)
    return totals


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

