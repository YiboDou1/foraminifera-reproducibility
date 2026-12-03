import sys
from pathlib import Path
from ultralytics import YOLO
job,data=map(Path,sys.argv[1:])
model=YOLO(job/'fit/weights/best.pt')
for split in ['val','test']:
    model.val(data=str(data),split=split,device='0',imgsz=640,batch=4,conf=.001,iou=.65,max_det=300,augment=False,save_txt=True,save_conf=True,plots=False,project=str(job),name=f'{split}-export',exist_ok=False)
