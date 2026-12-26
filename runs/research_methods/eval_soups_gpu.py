"""Evaluate soup checkpoints on GPU with official polygon protocol (run inside chroot)."""
import sys, json
from pathlib import Path
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf

mp = Path(sys.argv[1])
manifest = json.loads(mp.read_text())
out_dir = Path('/tmp/soup_evals')
out_dir.mkdir(parents=True, exist_ok=True)
results = {}
only_prefix = sys.argv[2] if len(sys.argv) > 2 else ''
for k, p in manifest.items():
    if k.endswith('_paths') or k.endswith('_scores') or not isinstance(p, str):
        continue
    if only_prefix and not k.startswith(only_prefix):
        continue
    r = tf.polygon_eval_weight(Path(p), out_dir, ROOT / 'runs/obb_v8_probes/data/labels/val', eval_device='0')
    results[k] = {'map50_95': r['map50_95'], 'class_ap': r['class_ap'], 'weight': p}
    print(f"SOUP {k}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)
out_json = Path(str(mp) + '.eval.json')
out_json.write_text(json.dumps(results, indent=2))
import os
os.chown(str(out_json), 1000, 1000)
