"""Compare the fixed final epoch to native seed 83 and v2 with both overlap conventions."""
import hashlib
import json
import os
import sys
from pathlib import Path
WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[2]
cores=sorted(set(range(16,20)) & os.sched_getaffinity(0)) or sorted(os.sched_getaffinity(0))[:4]
os.sched_setaffinity(0,cores)
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]=str(len(cores))
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_CONFIG_DIR']=str(WORK/'config/yolo')
os.environ['MPLCONFIGDIR']=str(WORK/'config/mpl')
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import torch_utils
from ultralytics.models.yolo.obb.val import OBBValidator
sys.path.insert(0,str(WORK.parent/'polygon_eval'))
import evaluate as polygon
torch_utils.NUM_THREADS=len(cores)
torch.set_num_threads(len(cores))


class VerifyShape(OBBValidator):
    def preprocess(self,batch):
        assert tuple(batch['img'].shape)==(1,3,640,640)
        return super().preprocess(batch)


def main():
    ckpt=WORK/'train/weights/last.pt'
    assert ckpt.is_file()
    conditions={'conf':0.001,'iou':0.7,'max_det':300,'imgsz':640,'rect':False,'batch':1,
                'device':'cpu','half':False,'augment':False,'plots':False,'workers':0}
    results={'inference':conditions, 'polygon':{},'ProbIoU':{},'sources':['https://arxiv.org/abs/2104.04015','https://arxiv.org/abs/2012.07177']}
    new=polygon.predict(ckpt,WORK/'polygon.npz')
    refs={'v2':(ROOT/'runs/obb_v2_no_dark/weights/best.pt',WORK.parent/'polygon_eval/v2_best.npz'),
          'native':(WORK.parent/'native/train/weights/last.pt',WORK.parent/'native/polygon.npz'),
          'paste':(ckpt,WORK/'polygon.npz')}
    for name,(weight,path) in refs.items():
        with np.load(path) as archive:
            assert archive['weight_sha256']==hashlib.sha256(weight.read_bytes()).hexdigest()
            res=polygon.report(polygon.Scorer(archive).ap(np.ones(len(archive['files']),dtype=np.int64)))
            results['polygon'][name]=res
            if name!='paste':
                results['polygon']['vs_'+name]=polygon.compare(archive,new,2000,17)
        print('POLYGON',name,res['polygon_mAP50'],res['polygon_mAP50_95'],flush=True)
        metric=YOLO(str(weight)).val(validator=VerifyShape,data=str(ROOT/'data_clean_v2_no_dark.yaml'),
                                    project=str(WORK/'val'),name=name,exist_ok=True,verbose=True,**conditions)
        assert int(sum(metric.nt_per_class))==116
        results['ProbIoU'][name]={'mAP50':float(metric.box.map50),'mAP50_95':float(metric.box.map),
            'classes':{polygon.NAMES[c]:dict(zip(('precision','recall','AP50','AP50_95'),map(float,metric.class_result(i))))
                       for i,c in enumerate(metric.ap_class_index)}}
        print('PROBIOU',name,float(metric.box.map50),float(metric.box.map),flush=True)
    (WORK/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__': main()
