#!/usr/bin/env bash
# Run in HOST terminal (has RTX 4060 GPU): bash runs/research_methods/run_host_gpu_batch.sh
set -u
cd /home/wxx/my_project/bs1
PY=.venv/bin/python
W=runs/obb_morning_soup/u6_r2_best.pt

echo "=== [Group 1/3] Loss fusion (KLD+angle+rareNeg) on original probe data ==="
$PY runs/research_methods/train_fusion_finetune.py \
  --weights "$W" --data runs/obb_v8_probes/data/data.yaml \
  --epochs 8 --lr 1e-4 --device 0 --eval-device 0 \
  --kld-alpha 0.25 --angle-gain 0.2 --neg-cls-weight 1,0.6,1,1,0.5,1 \
  --scale 0.12 --translate 0.04 --name fusion_kld_orig

echo "=== [Group 2/3] Loss fusion + Polar Copy-Move (cls4 augmented) ==="
$PY runs/research_methods/train_fusion_finetune.py \
  --weights "$W" --data runs/polar_copymove_data/data.yaml \
  --epochs 8 --lr 1e-4 --device 0 --eval-device 0 \
  --kld-alpha 0.25 --angle-gain 0.2 --neg-cls-weight 1,0.6,1,1,0.5,1 \
  --scale 0.12 --translate 0.04 --name fusion_pcopy

echo "=== [Group 3/3] Polar Copy-Move + lower-lr / smaller jitter (soup & ensemble diversity) ==="
$PY runs/research_methods/train_fusion_finetune.py \
  --weights "$W" --data runs/polar_copymove_data/data.yaml \
  --epochs 8 --lr 5e-5 --device 0 --eval-device 0 \
  --kld-alpha 0.2 --angle-gain 0.15 --neg-cls-weight 1,0.7,1,1,0.6,1 \
  --scale 0.06 --translate 0.02 --seed 107 --name fusion_pcopy_lr5

echo "=== ALL GROUPS DONE ==="
for n in fusion_kld_orig fusion_pcopy fusion_pcopy_lr5; do
  echo "--- $n leaderboard (top 3) ---"
  $PY -c "import json; rows=json.load(open('runs/research_methods/runs/$n/polygon_leaderboard.json')); [print(round(r['map50_95']*100,4), [round(x*100,2) for x in r['class_ap']], r['weight']) for r in rows[:3]]"
done
