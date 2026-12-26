#!/usr/bin/env bash
set -x
mount --bind /proc /host/proc || true
mount --bind /sys /host/sys || true
chroot /host /usr/bin/env HOME=/home/wxx YOLO_OFFLINE=true OMP_NUM_THREADS=8 bash -c '
cd /home/wxx/my_project/bs1
LOG=runs/research_methods/opt_two_methods.log
exec > >(tee -a "$LOG") 2>&1

S_BEST=runs/research_methods/soups/e16/r_top2_u6_65.pt
U6=runs/obb_morning_soup/u6_r2_best.pt
S06=runs/obb_v10_night/refine_s_transfer_06/weights/best.pt
S18=runs/obb_v10_night/refine_s_transfer_18/weights/epoch0.pt
DATA_ORIG=runs/obb_v8_probes/data/data.yaml
DATA_PC=runs/polar_copymove_data/data.yaml

run_grp () {
  local name=$1; shift
  echo "================ GROUP $name START $(date +%H:%M:%S) ================"
  .venv/bin/python runs/research_methods/train_fusion_finetune.py "$@" --name "$name" --device 0 --eval-device 0
  echo "================ GROUP $name END $(date +%H:%M:%S) ================"
  chown -R 1000:1000 runs/research_methods/runs/"$name" "$LOG" || true
}

# A. 报告方案1原方作用于当前最佳原生汤（52.85%）
run_grp opt1_kld_on_best52 --weights "$S_BEST" --data "$DATA_ORIG" \
  --epochs 8 --lr 1e-4 --kld-alpha 0.25 --angle-gain 0.2 --neg-cls-weight 1,0.6,1,1,0.5,1 \
  --scale 0.12 --translate 0.04

# B. 报告方案2原方（s06教师 + KLD/angle/负梯度）作用于 u6 起点
run_grp opt2_report_s06_u6 --weights "$U6" --data "$DATA_ORIG" \
  --teachers "$S06" --kd-temp 10 --kd-gain 1.0 \
  --epochs 8 --lr 1e-4 --kld-alpha 0.25 --angle-gain 0.2 --neg-cls-weight 1,0.6,1,1,0.5,1 \
  --scale 0.12 --translate 0.04

# C. 报告方案2原方作用于当前最佳原生汤
run_grp opt2_report_s06_on_best52 --weights "$S_BEST" --data "$DATA_ORIG" \
  --teachers "$S06" --kd-temp 10 --kd-gain 1.0 \
  --epochs 8 --lr 1e-4 --kld-alpha 0.25 --angle-gain 0.2 --neg-cls-weight 1,0.6,1,1,0.5,1 \
  --scale 0.12 --translate 0.04

# D. 温和损失融合 + 三教师（s06+s18+u6）LD-DFL 作用于当前最佳原生汤
run_grp opt_ld3_gentle_on_best52 --weights "$S_BEST" --data "$DATA_ORIG" \
  --teachers "$S06,$S18,$U6" --kd-temp 10 --kd-gain 1.2 \
  --epochs 12 --lr 4e-5 --kld-alpha 0.05 --angle-gain 0.05 --neg-cls-weight 1,0.85,1,1,0.85,1 \
  --scale 0.06 --translate 0.02 --seed 412

# E. 纯原生损失 + 双教师（s06+u6）LD-DFL + Polar Copy-Move 作用于当前最佳原生汤
run_grp opt_ld2_pure_pc_on_best52 --weights "$S_BEST" --data "$DATA_PC" \
  --plain-loss --teachers "$S06,$U6" --kd-temp 10 --kd-gain 1.5 \
  --epochs 12 --lr 4e-5 --scale 0.06 --translate 0.02 --seed 413

echo "ALL_OPT_TWO_METHODS_DONE"
' 
