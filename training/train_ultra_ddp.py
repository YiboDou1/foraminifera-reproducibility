"""Ultralytics 4-GPU DDP trainer entry (torchrun launches this file).

Usage (launched by torchrun --nproc_per_node=4):
  train_ultra_ddp.py <assets_dir> <data_yaml> <architecture> <name> <epochs> <seed> <project>

Only training happens here. val/test export + scoring is done separately (single GPU)
by the caller after torchrun finishes, to keep DDP ranks out of the exporter.
"""
import sys
from pathlib import Path
import ultralytics
from ultralytics import YOLO

assets, data, architecture, name, epochs, seed, project = sys.argv[1:]
assert ultralytics.__version__ == '8.4.215', ultralytics.__version__

settings = ultralytics.settings
loggers = ('sync', 'wandb', 'clearml', 'comet', 'mlflow', 'raytune', 'tensorboard')
settings.update({k: False for k in loggers if k in settings})

m = YOLO(Path(assets) / f'{architecture}.pt')
# torchrun sets RANK/LOCAL_RANK/WORLD_SIZE -> ultralytics detects it is already a
# DDP worker and will NOT spawn subprocesses (self.ddp=False).
# device lists 4 GPUs; total batch=32 -> 8 per GPU (same per-GPU load as before).
m.train(data=data, device='0,1,2,3', epochs=int(epochs), imgsz=960, batch=32, nbs=8,
        workers=4, seed=int(seed), deterministic=True, optimizer='SGD',
        lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        patience=0, cos_lr=False, close_mosaic=10,
        mosaic=1.0, mixup=0.0, multi_scale=0.0, amp=True,
        project=str(project), name=name, exist_ok=False, plots=False)
