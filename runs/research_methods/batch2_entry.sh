#!/usr/bin/env bash
set -ex
mount --bind /proc /host/proc || true
mount --bind /sys /host/sys || true
chroot /host /usr/bin/env HOME=/home/wxx YOLO_OFFLINE=true OMP_NUM_THREADS=8 bash -c '
cd /home/wxx/my_project/bs1
PY=.venv/bin/python

# 1) Smoke test teacher loading and DFL logits extraction
$PY - <<EOF
import sys, torch
sys.path.insert(0, "runs/research_methods")
from ultralytics import YOLO
from ld_dfl_distill import extract_dfl_logits
for p in ["runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt", "runs/obb_v10_night/refine_s_transfer_33/weights/epoch4.pt"]:
    m = YOLO(p, task="obb").model.eval().float().cuda()
    o = m(torch.zeros(1,3,640,640, device="cuda"))
    lg = extract_dfl_logits(o, m.criterion.reg_max if getattr(m,"criterion",None) else 16, 6) if not isinstance(o, tuple) else None
    # in eval mode Ultralytics returns tuple (decoded, raw_list)
    logits = extract_dfl_logits(o, 16, 6)
    print("SMOKE", p, "type(o)=", type(o), "logits shape=", logits.shape, flush=True)
EOF

# 2) Cache s-transfer branches into tta_cache_v4
cat > /tmp/s_models.json <<JSON
{
  "s18e0": "/home/wxx/my_project/bs1/runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt",
  "s18last": "/home/wxx/my_project/bs1/runs/obb_v10_night/refine_s_transfer_18/weights/last.pt",
  "s33e4": "/home/wxx/my_project/bs1/runs/obb_v10_night/refine_s_transfer_33/weights/epoch4.pt"
}
JSON
$PY runs/obb_morning_soup/cache_new_models_gpu.py --models-json /tmp/s_models.json --views orig,h,s576,s704,s704_h --base-cache /tmp/tta_cache_v3.pt --out-cache /tmp/tta_cache_v4.pt

# 3) Group A: u6(n) + s18(s) cross-arch teachers, plain loss + LD-KD
$PY runs/research_methods/train_fusion_finetune.py \
  --weights runs/obb_morning_soup/u6_r2_best.pt --data runs/polar_copymove_data/data.yaml \
  --epochs 8 --lr 3e-5 --device 0 --eval-device 0 \
  --plain-loss --teachers runs/obb_morning_soup/u6_r2_best.pt,runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt \
  --kd-temp 10 --kd-gain 1.0 --scale 0.06 --translate 0.02 --seed 301 --name kd_n2_s18

# 4) Group B: pure s teachers (s18 + s33), plain loss + LD-KD
$PY runs/research_methods/train_fusion_finetune.py \
  --weights runs/obb_morning_soup/u6_r2_best.pt --data runs/polar_copymove_data/data.yaml \
  --epochs 8 --lr 3e-5 --device 0 --eval-device 0 \
  --plain-loss --teachers runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt,runs/obb_v10_night/refine_s_transfer_33/weights/epoch4.pt \
  --kd-temp 10 --kd-gain 1.0 --scale 0.06 --translate 0.02 --seed 302 --name kd_s2_pure

# 5) Group C: clean plain-loss control without KD
$PY runs/research_methods/train_fusion_finetune.py \
  --weights runs/obb_morning_soup/u6_r2_best.pt --data runs/polar_copymove_data/data.yaml \
  --epochs 8 --lr 3e-5 --device 0 --eval-device 0 \
  --plain-loss --scale 0.06 --translate 0.02 --seed 301 --name plain_pcopy_lr3

chown -R 1000:1000 runs/research_methods/runs
echo "BATCH2 ALL DONE"
' 2>&1 | tee runs/research_methods/batch2.log
