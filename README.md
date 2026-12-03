# Source-aware evaluation of benthic foraminifera

Code and frozen evaluation inputs for the manuscript *Shared-source evaluation overestimates cross-source identification performance in benthic foraminifera*.

## Reproduce the core results on a CPU

Use Python 3.10 or newer in a fresh virtual environment.

    python -m pip install -r requirements.txt
    python materialize_dataset.py
    python score_detection.py
    python reproduce.py
    python render_results.py

- The first step after installation checks the original protocol allocations and all four fixed-budget panels.
- score_detection.py computes COCO AP50:95 from the original normalized YOLO detection exports for 12 protocol fits and eight fixed-budget fits. It checks the full and same-image protocol scores and the A-D gains against frozen results.
- reproduce.py verifies the agreement and loss counts for all five morphology fields and recounts the complete records. The reference descriptions are machine-derived pseudo-references. A missing option is masked, and an explicit null can be an agreeing, inapplicable answer.
- render_results.py exports an editable SVG of the detector contrasts and a CSV of the chamber-count loss in artifacts/.

Expected headline results are 14.56 and 17.92 percentage points on the separate full tests, 9.57 and 9.23 on the same 57 images, and a +2.87-point mean fixed-budget gain on the common 18 taxa. The chamber-count arithmetic is 2,343 - 449 - 169 - 8 = 1,717.

## Build the image datasets

Download Forams-detect.v5i.coco.zip from Plavetic et al. [Zenodo record 17608881](https://doi.org/10.5281/zenodo.17608881). Upstream images and annotations are CC BY 4.0. This repository includes the frozen membership and box metadata for the curated subset, with the original archive member names and SHA-256 hashes.

    python materialize_dataset.py --archive Forams-detect.v5i.coco.zip --split source --output data-source

Use fair or source for the original protocols. Use A-donor, A-target, B-donor, B-target, C-donor, C-target, D-donor, or D-target for the fixed-budget allocations. This rebuilds the archived image allocation and normalizes the stored boxes into YOLO labels. The generated dataset.yaml points to the local dataset. Each image is checked against the frozen SHA-256. The split manifests preserve the results of provenance grouping and optimization; this entry point does not regenerate the optimization.

## Training records and model provenance

The per-run configurations in training/ were captured from the 20 detector fits. Replace the LOCAL_INPUT placeholders with the local paths. For the YOLOv7-X DDP runs, the archived per-process batch size of 8 corresponds to a total batch of 32 on four GPUs. The original source-disjoint seed-18 checkpoints include resume details. Training used 300 epochs, YOLOv9-E inputs of 960 pixels, YOLOv7-X inputs of 640 pixels, and 640-pixel exports. The detector exports use confidence 0.001 and NMS IoU 0.65. The scored AP uses maxDets=100.

Upstream implementations and base weights remain subject to their own terms:
- [YOLOv7](https://github.com/WongKinYiu/yolov7)
- [YOLOv9](https://github.com/WongKinYiu/yolov9) and [Ultralytics](https://github.com/ultralytics/ultralytics)
- [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

The CPU scoring route uses frozen outputs and requires no model downloads or retraining. See training/README.md for the original training and export entry points and training/detector_checkpoints.json for the checkpoint hashes. Model binaries are distributed separately as Release assets when available. Use the matching upstream source and license described in training/README.md.

