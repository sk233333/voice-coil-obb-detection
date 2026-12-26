set -eu
suite=runs/obb_v9_literature
base=runs/obb_v8_probes
for setting in control head_only unfreeze scale800; do
    layers=10
    size=640
    case "$setting" in
        head_only) layers=22 ;;
        unfreeze) layers=0 ;;
        scale800) size=800 ;;
    esac
    .venv/bin/python -u runs/obb_v6/train_v6.py --start "$base/exp0/weights/epoch7.pt" --data-yaml "$base/data/data.yaml" --out "$suite/$setting" --seed 83 --epochs 2 --lr0 0.00005 --batch 8 --device 0 --workers 4 --freeze "$layers" --train-imgsz "$size" --eval-labels "$base/data/labels/val" > "$suite/$setting.log" 2>&1
done
