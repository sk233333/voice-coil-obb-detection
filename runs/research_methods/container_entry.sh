#!/usr/bin/env bash
set -x
mount --bind /proc /host/proc || true
mount --bind /sys /host/sys || true
chroot /host /usr/bin/env HOME=/home/wxx YOLO_OFFLINE=true OMP_NUM_THREADS=8 bash -c '
  cd /home/wxx/my_project/bs1
  nvidia-smi
  bash runs/research_methods/run_host_gpu_batch.sh 2>&1 | tee runs/research_methods/batch_gpu.log
'
