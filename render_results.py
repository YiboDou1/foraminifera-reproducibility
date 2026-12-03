"""Export editable source plots and chamber-count table from frozen scores."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reproduce import DATA, cascade_results

OUT = Path(__file__).resolve().parent / "artifacts"


def plot():
    stored = json.loads((DATA / "protocol_results.json").read_text("utf-8"))
    values = {(r["condition"], r["model"], r["panel"], r["seed"]): r["AP_percent"]
              for r in stored["individual_results"]}
    panels = json.loads((DATA / "exposure_results.json").read_text("utf-8"))["folds"]
    plt.rcParams["svg.fonttype"] = "none"
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.65), layout="constrained")
    labels = []
    for i, (panel, subset) in enumerate((("full", "Full tests"), ("paired", "Same 57 images"))):
        for j, (model, display) in enumerate((("yolov9e", "YOLOv9-E"), ("v7x", "YOLOv7-X"))):
            y = i * 2 + j
            labels.append(f"{subset}  {display}")
            scores = [values["fair", model, panel, s] - values["source", model, panel, s] for s in (18, 19, 20)]
            left.scatter(scores, [y] * 3, facecolor=["#cee2f1", "#f5e5b6"][i], edgecolor="#476881")
            left.text(21, y, f"{mean(scores):.2f}", va="center", ha="right", fontsize=8)
    left.set(yticks=list(range(4)), yticklabels=labels, xlim=(0, 22),
             xlabel="AP50:95 loss (pp)", title="a  Source-disjoint evaluation")
    left.invert_yaxis()
    for n, row in enumerate(r for r in panels if r["scope"] == "primary"):
        gain = row["target_minus_donor_pp"]["study_common18"]
        right.hlines(n, 0, gain, color="#b8ccdc")
        right.scatter(gain, n, color="#cee2f1", edgecolor="#476881")
        right.annotate(f"{gain:+.2f}", (gain, n), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    right.set(yticks=[0, 1, 2], yticklabels=["Fold A", "Fold B", "Fold C"],
              xlim=(0, 7), xlabel="AP50:95 gain (pp)", title="b  Target-source control")
    right.invert_yaxis()
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#edf0f2")
    fig.savefig(OUT / "detection_contrasts.svg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot()
    totals = cascade_results()
    with (OUT / "chamber_count_loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(totals))
        writer.writeheader()
        writer.writerow(totals)
