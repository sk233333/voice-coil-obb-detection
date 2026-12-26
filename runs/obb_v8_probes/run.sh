set -eu
probe=runs/obb_v8_probes
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
exec taskset -c "$3" .venv/bin/python -u runs/obb_v6/train_v6.py --start "$2" --data-yaml "$probe/data/data.yaml" --out "$probe/$1" --seed 83 --epochs 10 --threads 6 --lr0 0.0002 --freeze 10 --batch 8 --eval-labels "$probe/data/labels/val" > "$probe/$1.log" 2>&1
