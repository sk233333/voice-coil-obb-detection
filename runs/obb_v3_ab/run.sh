#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
work=runs/obb_v3_ab
trap 'echo FAILED > "$work/status.txt"' ERR
printf 'BASELINE\n' > "$work/status.txt"
export YOLO_CONFIG_DIR=/tmp/bs1-yolo MPLCONFIGDIR=/tmp/bs1-mpl YOLO_OFFLINE=true OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python=.venv/bin/python
"$python" -u "$work/evaluate.py" v2_best > "$work/val_baseline.log" 2>&1
settings=(--weights runs/obb_v2_no_dark/weights/best.pt --device cpu --epochs 20 --batch 8 --lr0 0.0002 --mosaic 0 --close-mosaic 0 --patience 20)
printf 'A_CROP\n' > "$work/status.txt"
"$python" -u scripts/train.py "${settings[@]}" --data data_clean_v2_no_dark.yaml --name obb_v3_a_crop > "$work/a_crop.log" 2>&1
"$python" -u "$work/evaluate.py" a_best a_last > "$work/val_a.log" 2>&1
printf 'B_FULL\n' > "$work/status.txt"
"$python" -u scripts/train.py "${settings[@]}" --data "$work/data_full.yaml" --name obb_v3_b_full > "$work/b_full.log" 2>&1
"$python" -u "$work/evaluate.py" b_best b_last > "$work/val_b.log" 2>&1
printf 'COMPLETE\n' > "$work/status.txt"
