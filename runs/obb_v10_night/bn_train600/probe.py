"""Recalibrate running moments with original training images in inference geometry."""
from pathlib import Path
import json
import random
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

folder = Path(__file__).resolve().parent
root = folder.parents[2]
base = root / 'runs/obb_v8_probes'
sys.path.insert(0, str(root / 'runs/obb_v4/polygon_eval'))
import evaluate


class Images(Dataset):
    def __init__(self):
        manifest = json.loads((base / 'manifest.json').read_text())
        self.files = [root/'data/images/train'/name for split,name,_,_ in manifest if split == 'train']
        assert len(set(self.files)) == len(self.files) == 600
        random.Random(830).shuffle(self.files)
        self.resize = LetterBox(new_shape=(640, 640), auto=False, stride=32)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        bgr = self.resize(image=cv2.imread(str(self.files[index])))
        return torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))


if __name__ == '__main__':
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    source = folder.parent / 'refine_mirror_n_14/weights/last.pt'
    model = YOLO(str(source)).model.float().cuda().eval()
    layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert layers
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    loader = DataLoader(Images(), batch_size=8, num_workers=4)
    with torch.no_grad():
        for batch in loader:
            model(batch.cuda().float().div_(255.))
    assert all(layer.num_batches_tracked.item() == 75 for layer in layers)
    model.cpu().eval()
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    for original, updated in zip(checkpoint['model'].parameters(), model.parameters(), strict=True):
        assert torch.equal(original.float(), updated)
    for old, new in zip((m for m in checkpoint['model'].modules() if isinstance(m, torch.nn.BatchNorm2d)), layers, strict=True):
        new.momentum = old.momentum
    checkpoint.update(model=model, ema=None, optimizer=None, epoch=-1)
    path = folder/'model.pt'
    torch.save(checkpoint,path)
    a = evaluate.predict(path,folder/'val.npz',base/'data/labels/val')
    b = np.load(folder.parent/'refine_mirror_n_14/eval/last.npz')
    result = evaluate.compare(b,a,2000,17)
    result.update(unique_train_images=600,batches=75,workers=4,batchnorm_layers=len(layers))
    (folder/'comparison.json').write_text(json.dumps(result,indent=2))
    print(result['candidate']['polygon_mAP50_95'], flush=True)
