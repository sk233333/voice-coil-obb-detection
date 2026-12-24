"""Repeat the six-epoch native recipe after replacing 32 same-class examples with paired transplants."""
import os
from pathlib import Path
WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[2]
cores=sorted(set(range(16,20)) & os.sched_getaffinity(0)) or sorted(os.sched_getaffinity(0))[:4]
os.sched_setaffinity(0,cores)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]=str(len(cores))
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_CONFIG_DIR']=str(WORK/'config/yolo')
os.environ['MPLCONFIGDIR']=str(WORK/'config/mpl')
for k in ('YOLO_CONFIG_DIR','MPLCONFIGDIR'): Path(os.environ[k]).mkdir(exist_ok=True,parents=True)
import cv2
import torch
from ultralytics import YOLO
from ultralytics.utils import torch_utils
torch_utils.NUM_THREADS=len(cores)
torch.set_num_threads(len(cores))
cv2.setNumThreads(1)

YOLO(str(ROOT/'runs/obb_v2_no_dark/weights/best.pt')).train(
    data=str(WORK/'dataset.yaml'), project=str(WORK), name='train', exist_ok=False,
    epochs=6,batch=8,imgsz=640,workers=0,device='cpu',deterministic=True,seed=83,
    optimizer='AdamW',lr0=0.00025,warmup_epochs=0.,warmup_bias_lr=0.00025,
    lrf=0.1,cos_lr=True,momentum=.937,weight_decay=.0005,nbs=32,freeze=10,
    mosaic=0.,close_mosaic=0,fliplr=0,flipud=0,degrees=0.,translate=0.,scale=0.,
    shear=0.,perspective=0.,mixup=0.,cutmix=0.,copy_paste=0.,
    hsv_h=.002,hsv_s=.08,hsv_v=.12,val=False,amp=False,save=True,plots=False)
