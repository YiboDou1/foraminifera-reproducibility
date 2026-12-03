# Detector training code and licensing

This directory preserves the training and export entry points used for the
detector fits, plus the captured per-run settings. These are separate from the
standalone CPU evaluation code at repository root.

- YOLOv7-X uses the upstream [YOLOv7 source](https://github.com/WongKinYiu/yolov7)
  and training checkpoint. The wrapper sets the requested seed. The YOLOv7-X
  training entry point is distributed with GPL-3.0 terms in this directory.
- YOLOv9-E uses the training checkpoint and Ultralytics 8.4.215. The
  Ultralytics-based training and export entry points are distributed with
  AGPL-3.0 terms in this directory. Use the corresponding
  [Ultralytics source](https://github.com/ultralytics/ultralytics).
- These terms are distinct from the MIT license for the standalone CPU
  evaluation scripts. Retain the upstream notices and use the corresponding
  code when redistributing trained checkpoints.

## YOLOv9-E run

Build a split with materialize_dataset.py, install the archived Ultralytics
version with PyTorch 2.5.1/CUDA 12.1, and provide the original yolov9e.pt
initialization checkpoint in the assets directory. For A-D, omit the test
key from a separate copy of the dataset YAML for training. Select four
visible devices through CUDA_VISIBLE_DEVICES before launching.

    torchrun --standalone --nproc_per_node=4 training/train_ultra_ddp.py assets data-source/dataset.yaml yolov9e fit 300 19 run-v9-s19
    python training/export_ultra.py run-v9-s19 data-source/dataset.yaml

## YOLOv7-X run

In the upstream YOLOv7 checkout, invoke train_yolov7_seeded.py by its path:

    torchrun --standalone --nproc_per_node=4 /path/to/train_yolov7_seeded.py --seed 19 --cfg cfg/training/yolov7x.yaml --hyp data/hyp.scratch.p5.yaml --weights /path/to/yolov7x_training.pt --data /path/to/dataset.yaml --img 640 640 --batch-size 32 --epochs 300 --workers 4 --project /path/to/run --name fit

Export from the upstream checkout with test.py, at 640 resolution and using
confidence 0.001 and NMS IoU 0.65. Use no-trace, save-txt and save-conf as in
the original export. The historical source-disjoint seed-18 resume is
documented in its archived run settings. The CPU scoring workflow uses the
actual saved test exports, so it is independent of GPU-level rerun variance.
