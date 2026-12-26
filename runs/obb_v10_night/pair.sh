set -eu
suite=runs/obb_v10_night
base=runs/obb_v8_probes
export YOLO_CONFIG_DIR="$PWD/$suite/runtime"
mkdir -p "$YOLO_CONFIG_DIR"
train() {
    name=$1
    layers=$2
    shift 2
    .venv/bin/python -u runs/obb_v6/train_v6.py --start "$base/exp0/weights/epoch7.pt" --data-yaml "$base/data/data.yaml" --out "$suite/$name" --seed 83 --epochs 4 --lr0 0.00005 --batch 8 --device 0 --workers 4 --freeze "$layers" --train-imgsz 640 --eval-labels "$base/data/labels/val" "$@" > "$suite/$name.log" 2>&1
}
train unfreeze4 0
.venv/bin/python "$suite/mine.py" > "$suite/mining.log" 2>&1
train mined4 10 --train-list "$suite/hard.txt"
train control4 10
