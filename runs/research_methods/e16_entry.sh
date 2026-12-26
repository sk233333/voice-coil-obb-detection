#!/usr/bin/env bash
set -x
mount --bind /proc /host/proc || true
mount --bind /sys /host/sys || true
chroot /host /usr/bin/env HOME=/home/wxx YOLO_OFFLINE=true OMP_NUM_THREADS=8 bash -c '
cd /home/wxx/my_project/bs1
.venv/bin/python runs/research_methods/train_fusion_finetune.py \
  --weights runs/obb_morning_soup/u6_r2_best.pt --data runs/polar_copymove_data/data.yaml \
  --epochs 16 --lr 4e-5 --device 0 --eval-device 0 \
  --plain-loss --teachers runs/obb_morning_soup/u6_r2_best.pt,runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt \
  --kd-temp 10 --kd-gain 1.5 --scale 0.06 --translate 0.02 --seed 305 --name kd_n2_s18_e16
chown -R 1000:1000 runs/research_methods/runs
echo E16_DONE
'
