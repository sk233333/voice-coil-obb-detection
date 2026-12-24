"""Fixed-square, batch-one local OBB reference metrics for the six fixed checkpoints."""
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.obb.val import OBBValidator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATES = {
    'v2': ROOT / 'runs/obb_v2_no_dark/weights/best.pt',
    'v3_a': ROOT / 'runs/obb_v3_a_crop/weights/best.pt',
    'v3_b': ROOT / 'runs/obb_v3_b_full/weights/best.pt',
    'soup': OUT.parent / 'soup/best.pt',
    'tfa': OUT / 'tfa/best.pt',
    'tfa_kld': OUT / 'tfa_kld/best.pt',
}


class FixedShapeValidator(OBBValidator):
    def preprocess(self, batch):
        assert tuple(batch['img'].shape) == (1, 3, 640, 640)
        return super().preprocess(batch)


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for name, ckpt in CANDIDATES.items():
        results = YOLO(str(ckpt)).val(validator=FixedShapeValidator, data=str(ROOT / 'data_clean_v2_no_dark.yaml'),
                                  device='cpu', batch=1, workers=0, imgsz=640, rect=False, plots=False, verbose=True,
                                  project=str(OUT / 'fixed640'), name=name, exist_ok=True)
        record = {
            'mAP50': float(results.box.map50), 'mAP50-95': float(results.box.map),
            'classes': {str(c): dict(zip(('precision','recall','AP50','AP50-95'),
                                         map(float,results.class_result(i))))
                        for i,c in enumerate(results.ap_class_index)},
            'weights_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            'shape_checked': [1,3,640,640],
            'images': len(list((ROOT / 'data_clean_v2/images/val').glob('*.bmp'))),
            'instances': int(sum(results.nt_per_class)),
        }
        assert record['images'] == 100 and record['instances'] == 116
        (OUT/'fixed640'/name/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
        print('SQUARE', name, record['mAP50'], record['mAP50-95'], record['classes']['4'],flush=True)


if __name__ == '__main__':
    main()
