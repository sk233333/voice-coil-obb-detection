from pathlib import Path
import json
import sys

import numpy as np
import torch
from ultralytics import YOLO

folder = Path(__file__).resolve().parent
project = folder.parents[2]
sys.path.insert(0, str(project / 'runs/obb_v4/polygon_eval'))
import evaluate

torch.set_num_threads(2)
sources = [folder.parent/'refine_mirror_n_14/weights/last.pt', folder.parent/'distill_loader117/train/weights/epoch1.pt']
models = [YOLO(str(path)).model.cpu().float().eval() for path in sources]
states = [model.state_dict() for model in models]
with torch.no_grad():
    for name, tensor in states[0].items():
        if tensor.is_floating_point():
            tensor.copy_(torch.stack([state[name] for state in states]).mean(0))
weights = folder / 'model.pt'
model = torch.load(sources[0], map_location='cpu', weights_only=False)
model.update(model=models[0], ema=None, optimizer=None, epoch=-1, updates=0)
torch.save(model, weights)
archive = evaluate.predict(weights, folder / 'val.npz', project / 'runs/obb_v8_probes/data/labels/val')
baseline = np.load(folder.parent / 'refine_mirror_n_14/eval/last.npz')
comparison = evaluate.compare(baseline, archive, 2000, 17)
comparison['sources'] = [str(source) for source in sources]
(folder / 'comparison.json').write_text(json.dumps(comparison, indent=2))
print(evaluate.report(evaluate.Scorer(archive).ap(np.ones(100, int))))
