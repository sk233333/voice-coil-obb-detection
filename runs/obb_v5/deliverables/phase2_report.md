# 阶段二（分类别难例训练）与第 5 节评估/导出核验回报

时间：2026-12-24 GMT+8 · 执行窗口：Agent 2（Craft）· 设备：CPU（`torch 2.4.1+cpu`，`cuda.is_available()=False`，32 逻辑核，训练固定 8 线程/核 8–15）· Ultralytics 8.3.200 / ONNX Runtime 1.23.2

## 1. 起点、清单与训练预算

- 起点权重：`runs/obb_v4/native/train/weights/last.pt`，SHA-256 `ffcec32630ee5e7a381beb38d00c5d741ebaf654c6560592f31e4b219b45e294`；五组均从同一权重开始。
- 标签：E0 用 `data/labels_v2/train`；E1/E2 用 `runs/obb_v5/labels_v5/train`（SHA-256 `7b72267b...`，仅 7 个 4 类框收紧）。
- 固定训练配方：640 全图、无 Mosaic/翻转/裁图/平移/缩放/旋转/混合增强，`hsv_h/s/v=0.002/0.08/0.12`、`batch=8`、`nbs=32`、`AdamW`、`lr0=0.00025`、`lrf=0.1`、`cos_lr=True`、`wd=0.0005`、`warmup_epochs=0`、`freeze=10`、`amp=False`、`val=False`、`rect=False`、`workers=0`、`deterministic=True`、seed 固定，6 轮，固定第 6 轮 `last.pt`（另存 `weights/frozen_last.pt` 并记 SHA）。
- 图像清单（每组 211 张/轮，含 4 类的 23 张图全部在清单中，组配额实际 `{0:51,1:6,2:49,3:58,4:22,5:25}`；4 组只有 22 张且配额和 212 不可达，多类优先已使第 23 张 4 类图落入被全量保留的 1/5 组）：
  - E0/E1 seed83：211 张沿用 v4 seed83 冻结清单（`runs/obb_v4/native/sampling.csv`）；E2 seed83：同配额/优先级，0/1/4/5 组同 E0，2/3 组按类错误感知难度 40% 难例+随机补足，模板精确匹配上限 ≤2 张。
  - seed84：对照 E1 用 v4 seed84 冻结清单；候选 E2 用同规则 seed84 新抽样，两份名单分别保存。
- DataLoader 单 batch 校验（5 组全部通过）：图张量 `[8,3,640,640]`、每图标签逐行对应源标签文件、`invalid_boxes=0`、4 类图数 23 生效。校验结果见 `deliverables/checks/*_dataloader_check.json`。

| 实验 | 种子 | 样本数/轮 | 总样本位置 | 总 batch | optimizer 更新 | 每轮时长(s) | 训练总时长(s) | 第 6 轮 `last.pt` SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| E0 | 83 | 211 | 1266 | 162 | 40 | 32.4/25.1/24.7/25.1/24.3/24.2 | 169.8 | `855e4cd92f2d` |
| E1 | 83 | 211 | 1266 | 162 | 40 | 26.1/24.1/24.1/23.3/23.5/23.3 | 159.0 | `bcfadfdfee1f` |
| E2 | 83 | 211 | 1266 | 162 | 40 | 25.0/26.5/28.2/24.8/24.6/23.1 | 166.8 | `618f6c24c1ce` |
| E1（复核对照） | 84 | 211 | 1266 | 162 | 40 | 26.3/25.0/24.8/24.0/24.3/24.2 | 164.3 | `03a26ce41154` |
| E2（复跑候选） | 84 | 211 | 1266 | 162 | 40 | 27.9/23.3/23.5/23.1/23.2/21.6 | 154.9 | `60c42e67fd0a` |

每组保存 `args.yaml`、`results.csv`、`train.log`、`train_budget.json`、`dataset_meta.json`、`dataloader_check.json` 与 `weights/{last,best,frozen_last}.pt`。

## 2. 错例诊断与排序

- `runs/obb_v5/errors/train_error_cases.csv`（704 GT 行 + 7 高置信误检行）+ `train_error_summary.json` + 原始预测缓存 `train_predictions.npz`。
- 704 个训练 GT：695 correct、8 localization、1 misclass、0 not_found；未分配高置信预测 7 个记为 false_positive。错例集中在 2/3/4 类（2 类 5、3 类 1、4 类 3）。
- 规则按协议 literal 优先级（misclass > localization > low_confidence > not_found），候选池 `conf≥0.001`、诊断阈值 0.05、匹配 IoU 0.50；抽看 13 张图/16 个错误行的叠图（`overlays/errcases/error_cases_sheet.jpg`）：localization 为同类别框偏移/长条铜线口径差，唯一 misclass（C1_4693）是 5 个 `pending_confirm` 争议 4 类框之一，误检为低分杂散铜预测，无明显不合理规则，**规则未改，清单冻结**。记录见 `notes/error_case_review.json`。
- 类频次/重复模板/抽样名单见 `lists/sampling_summary_seed{83,84}.json` 与 `lists/e{0,1,2}_seed{83,84}.csv`；2/3 类选中图同模板最多 2 张（0 例外），4 类 23 张全覆盖。

## 3. 同口径指标（100 张公开调参图，conf=0.001 / 旋转 NMS IoU 0.7 / max_det 300 / batch 1 / 640 全图）

主指标为六类原图凸四边形多边形 mAP50–95；括号内为该类 AP50–95。召回为固定诊断阈值 `conf≥0.05`、匹配 `polygon IoU≥0.50` 的 `TP/GT`。

| 模型 | mAP50 | mAP50–95 | AP75 | 五缺陷均值 AP50–95 | 2 类 | 3 类 | 4 类 | 4 类召回 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 基线 | 56.30 | **41.46** | 34.09 | 29.75 | 2.57 | 12.58 | 2.01 | 2/16 |
| E0 seed83 | 58.03 | 41.23 | 34.23 | 29.48 | 3.40 | 10.72 | 1.34 | 2/16 |
| E1 seed83 | 56.91 | 41.43 | 34.06 | 29.72 | 2.89 | 10.97 | 3.17 | 2/16 |
| E2 seed83 | 54.86 | **41.71** | 34.22 | 30.06 | 3.02 | 12.16 | 3.90 | 2/16 |
| E1 seed84 | 62.02 | **42.09** | 34.15 | 30.50 | 5.65 | 11.50 | 3.86 | 2/16 |
| E2 seed84 | 53.19 | 41.50 | 34.70 | 29.80 | 3.18 | 12.49 | 3.56 | 2/16 |

2/3/4 类的完整三项指标（`AP50 / AP50–95 (%) / 固定阈值召回 TP/GT`）：

| 模型 | 2 类 Left_Pad | 3 类 Right_Pad | 4 类 Coil_Stray |
|---|---|---|---|
| v4 | 12.08 / 2.57 / 10/31 | 37.04 / 12.58 / 14/27 | 10.89 / 2.01 / 2/16 |
| E0 seed83 | 17.10 / 3.40 / 11/31 | 34.75 / 10.72 / 14/27 | 6.44 / 1.34 / 2/16 |
| E1 seed83 | 16.61 / 2.89 / 11/31 | 33.97 / 10.97 / 14/27 | 10.89 / 3.17 / 2/16 |
| E2 seed83 | 16.23 / 3.02 / 12/31 | 33.73 / 12.16 / 12/27 | 11.25 / 3.90 / 2/16 |
| E1 seed84 | 46.97 / 5.65 / 19/31 | 34.30 / 11.50 / 15/27 | 10.89 / 3.86 / 2/16 |
| E2 seed84 | 6.53 / 3.18 / 6/31 | 33.76 / 12.49 / 14/27 | 10.89 / 3.56 / 2/16 |

逐类 AP50 与全部指标见 `deliverables/phase2_summary.json`。基线各类 AP50–95：`Normal_Coil` 100%、`Coil_displacement` 32.76%、`Left_Pad_Stray_Copper` 2.57%、`Right_Pad_Stray_Copper` 12.58%、`Coil_Stray_Copper` 2.01%、`Coil_missing` 98.83%；`Coil_displacement` AP50 78.00%、固定阈值召回 8/10。

### 配对比较（以图为单位，2,000 次，种子 17；差值与 95% 区间均为百分点）

| 对比 | Δ mAP50–95 | 95% 区间 | Δ 五缺陷均值 | 95% 区间 | Δ AP75 | 模板无重复 83 张 2/3/4 均值 Δ |
|---|---:|---|---:|---|---:|---:|
| E0 vs v4 (seed83) | -0.22 | [-1.05, 0.74] | -0.27 | [-1.26, 0.89] | +0.14 | -1.09 [-2.77, 0.78] |
| E1 vs v4 (seed83) | -0.02 | [-1.02, 0.71] | -0.03 | [-1.23, 0.85] | -0.03 | -0.64 [-2.63, 0.74] |
| E2 vs v4 (seed83) | +0.26 | [-0.59, 1.03] | +0.31 | [-0.70, 1.24] | +0.13 | +0.15 [-1.39, 1.89] |
| E1 vs E0 (seed83，修标效应) | +0.20 | [-0.74, 0.74] | +0.24 | [-0.88, 0.89] | -0.17 | +0.45 [-1.57, 1.62] |
| E2 vs E1 (seed83，采样效应) | +0.28 | [-0.40, 1.15] | +0.34 | [-0.48, 1.38] | +0.16 | +0.79 [-0.33, 2.70] |
| E1 vs v4 (seed84) | +0.63 | [-0.56, 1.68] | +0.75 | [-0.67, 2.01] | +0.06 | +0.19 [-2.40, 1.90] |
| E2 vs v4 (seed84) | +0.04 | [-0.84, 1.02] | +0.05 | [-1.01, 1.22] | +0.60 | +1.21 [-1.16, 2.92] |
| E2 vs E1 (seed84，采样效应) | -0.58 | [-1.51, 0.54] | -0.70 | [-1.82, 0.65] | +0.55 | +1.02 [-1.47, 3.41] |

- 缺类重采样跳过次数：所有主指标对比 `0/2000`；固定阈值召回重采样 `0/2000`。AP75 与召回均复用同一 2,000 次图像重采样索引（种子 17），见 `eval/extended_*.json`。
- 逐类变化（AP50–95 百分点，取自 `phase2_summary.json`）：
  - seed83：E1 vs E0 中 4 类 +1.83、3 类 +0.25、2 类 -0.51、1 类 -0.37；E2 vs E1 中 3 类 +1.19、4 类 +0.73、2 类 +0.13、1 类 -0.37。
  - 相对 v4：E2 seed83 为 4 类 +1.88、2 类 +0.45、5 类 +0.47、3 类 -0.43、1 类 -0.85；E1 seed84 为 2 类 +3.08（区间 [0.51, 5.23]）、4 类 +1.85、5 类 +0.47、3 类 -1.09、1 类 -0.56；E2 seed84 为 4 类 +1.55、2 类 +0.61、5 类 +0.47、3 类 -0.09、1 类 -2.28。
  - **退步类别**：`Coil_displacement`（1 类）与 `Right_Pad_Stray_Copper`（3 类）在多数候选/种子中相对 v4 下降；4 类 AP50–95 在 E1/E2 两组种子均上升（但 4 类固定阈值召回仍是 2/16，未增）。
- 模板无重复子组（排除 17 张含训练焊盘四点模板的验证图，余 83 张）：各对比 2/3/4 均值区间均跨 0（见上表），不能确认缺陷类增益独立于模板记忆。模板 17 张子组与本轮结果单列在 `eval/extended_*.json`。

## 4. 结论（简短）

- **哪组胜出**：seed83 初筛点估计最高为 **E2**（41.71%，较 v4 +0.26、较 E1 +0.28），但两者区间均跨 0；seed84 复跑 **E2 未复现优势**（E2 41.50 vs E1 42.09，E2−E1 = -0.58），E1 在 seed84 点估计最高（42.09）。两粒种子综合没有稳定胜出组。
- **哪类退步**：`Right_Pad_Stray_Copper`（3 类）与 `Coil_displacement`（1 类）相对 v4 多数下降；`Coil_Stray_Copper`（4 类）AP50–95 有上升但召回仍 2/16。
- **增益是否验证**：**未验证**。主指标与五缺陷均值区间均跨 0（五缺陷均值：E2 seed83 +0.31 [-0.70,1.24]，E2 seed84 +0.05 [-1.01,1.22]），且两组种子方向不一致；A1 复核口径落地项（2/3 外接凸包/铜线终点统一、无 2/3/4 图查漏标）在现有 `audit/` 与 `labels_v5/` 交付物中未见落地记录，E1 缺陷类变化存在标签口径混杂，不能单独归因于修标。按协议 §4.2，**保留 v4 为提交候选**，本轮仅报告实测差值，不晋级。
- **盲测是否完成**：**未完成/未新建**——无新增真图，无盲测集；所有结论限定为公开 100 张调参集结果。模板无重复子组是事后诊断，不等同盲测。

## 5. 导出与格式核验（E2 seed83 候选，最高 seed83 点估计；v4 仍为提交候选）

- 命令：`export_check.py CANDIDATE NEW_DIR --baseline BASE --samples 2000 --seed 17`；输出目录 `runs/obb_v5/verified_e2_seed83`（核验通过，耗时约 19 s）。
- 候选 `model.onnx`：10,838,879 字节，SHA-256 `f054f3cbed8538cb34a1ce938b06267224ec8a7dc7da2e5c71ce2686bf650f4a`；opset 17、FP32、单输入 `[1,3,640,640]`、唯一原始输出 `[1,11,8400]`、无 NMS/量化/自定义算子，16 项格式检查全 PASS；真实图 PyTorch vs ONNX 原始输出最大差 box 0.000427 px、score 1.91e-6、angle 3.58e-6 rad；ONNX 在完整 100 张图实跑多边形 mAP50–95 = 41.71%（与 PyTorch 一致），`submission.zip` 仅含 `model.onnx`（SHA-256 `78c13455b767c81ccc74994953b9a08e5610dbe2c86a6ee680c3a0e3ea5fcf25`）。
- 基线同样导出并核验：`runs/obb_v5/verified_e2_seed83/baseline/`，ONNX mAP50–95 41.46%，真实图输出最大差 0.000504 px。
- 官方格式与隐藏集分数仍以平台实测为准；赛事文档 `8.14.8` 版本待官方确认（沿用协议 §0.4 注意事项）。本轮未上报 ProbIoU 指标（仅多边形主口径）。

## 6. 受保护内容核对

- `runs/obb_v4/` 与 `data/labels_v2/`：对 `runs/obb_v5/audit/preserve_hashes.sha256` 4,135 条逐文件核对，0 变更（`runtime/preserve_check.log`）。
- `protocol.md`、`split_manifest.csv`、`label_changes.csv` 只读未改：`split_manifest.csv` SHA `952dca35...`、`label_changes.csv` SHA `23e03142...` 与协议登记一致。
- 所有新产物均写入 `runs/obb_v5/` 下的新目录；未运行 `runs/obb_v4/native/train_native.py`。

## 7. 可复跑命令

```bash
cd /home/wxx/my_project/bs1
export YOLO_CONFIG_DIR="$PWD/runs/obb_v5/runtime/yolo" MPLCONFIGDIR="$PWD/runs/obb_v5/runtime/mpl" YOLO_OFFLINE=true

# 1) 错例诊断（起点一次性 640 推理）
.venv/bin/python runs/obb_v5/src/build_error_cases.py --weights runs/obb_v4/native/train/weights/last.pt --rule-order literal

# 2) 冻结清单（seed 83 与 seed 84）
.venv/bin/python runs/obb_v5/src/build_lists.py --seed 83
.venv/bin/python runs/obb_v5/src/build_lists.py --seed 84

# 3) 准备数据集 + DataLoader 单 batch 校验（以 E0 为例，其余替换路径/种子）
.venv/bin/python runs/obb_v5/src/train_v5.py --labels data/labels_v2/train --list runs/obb_v5/lists/e0_seed83.csv --out runs/obb_v5/e0_seed83 --seed 83 --prepare-only
.venv/bin/python runs/obb_v5/src/check_dataloader.py --dataset runs/obb_v5/datasets/e0_seed83 --labels data/labels_v2/train --list runs/obb_v5/lists/e0_seed83.csv --out runs/obb_v5/e0_seed83/dataloader_check.json --seed 83

# 4) 训练（E0/E1/E2 seed83 与 E1/E2 seed84；参数已固定，输出目录不可预存在除 meta/check 外内容）
.venv/bin/python runs/obb_v5/src/train_v5.py --start runs/obb_v4/native/train/weights/last.pt --labels data/labels_v2/train --list runs/obb_v5/lists/e0_seed83.csv --out runs/obb_v5/e0_seed83 --seed 83 --threads 8 > runs/obb_v5/runtime/logs/e0_seed83.log 2>&1
.venv/bin/python runs/obb_v5/src/train_v5.py --start runs/obb_v4/native/train/weights/last.pt --labels runs/obb_v5/labels_v5/train --list runs/obb_v5/lists/e1_seed83.csv --out runs/obb_v5/e1_seed83 --seed 83 --threads 8 > runs/obb_v5/runtime/logs/e1_seed83.log 2>&1
.venv/bin/python runs/obb_v5/src/train_v5.py --start runs/obb_v4/native/train/weights/last.pt --labels runs/obb_v5/labels_v5/train --list runs/obb_v5/lists/e2_seed83.csv --out runs/obb_v5/e2_seed83 --seed 83 --threads 8 > runs/obb_v5/runtime/logs/e2_seed83.log 2>&1
.venv/bin/python runs/obb_v5/src/train_v5.py --start runs/obb_v4/native/train/weights/last.pt --labels runs/obb_v5/labels_v5/train --list runs/obb_v5/lists/e1_seed84.csv --out runs/obb_v5/e1_seed84 --seed 84 --threads 8 > runs/obb_v5/runtime/logs/e1_seed84.log 2>&1
.venv/bin/python runs/obb_v5/src/train_v5.py --start runs/obb_v4/native/train/weights/last.pt --labels runs/obb_v5/labels_v5/train --list runs/obb_v5/lists/e2_seed84.csv --out runs/obb_v5/e2_seed84 --seed 84 --threads 8 > runs/obb_v5/runtime/logs/e2_seed84.log 2>&1

# 5) 同口径预测、配对比较、扩展指标（AP75/固定阈值召回/模板子组）
EVAL=runs/obb_v4/polygon_eval/evaluate.py
.venv/bin/python "$EVAL" predict runs/obb_v4/native/train/weights/last.pt runs/obb_v5/eval/v4.npz
.venv/bin/python "$EVAL" predict runs/obb_v5/e2_seed83/weights/last.pt runs/obb_v5/eval/e2_seed83.npz
.venv/bin/python "$EVAL" compare runs/obb_v5/eval/v4.npz runs/obb_v5/eval/e2_seed83.npz --samples 2000 --seed 17 > runs/obb_v5/eval/e2_seed83_vs_v4.json
.venv/bin/python runs/obb_v5/src/extended_metrics.py runs/obb_v5/eval/v4.npz runs/obb_v5/eval/e2_seed83.npz runs/obb_v5/eval/extended_e2_seed83_vs_v4.json --samples 2000 --seed 17

# 6) 导出与核验
.venv/bin/python runs/obb_v4/polygon_eval/export_check.py runs/obb_v5/e2_seed83/weights/last.pt runs/obb_v5/verified_e2_seed83 --baseline runs/obb_v4/native/train/weights/last.pt --samples 2000 --seed 17

# 7) 汇总
.venv/bin/python runs/obb_v5/src/make_summary.py
```

## 8. 交接文件索引

- 清单：`runs/obb_v5/lists/e{0,1,2}_seed{83,84}.csv`、`sampling_summary_seed{83,84}.json`
- 错例：`runs/obb_v5/errors/train_error_cases.csv`、`train_error_summary.json`、`train_predictions.npz`；抽看记录 `notes/error_case_review.json`、叠图 `overlays/errcases/error_cases_sheet.jpg`
- 训练：`runs/obb_v5/{e0_seed83,e1_seed83,e2_seed83,e1_seed84,e2_seed84}/`（`args.yaml`、`train.log`、`results.csv`、`train_budget.json`、`weights/frozen_last.pt`、`dataset_meta.json`、`dataloader_check.json`）
- 评估：`runs/obb_v5/eval/{v4,e0_seed83,e1_seed83,e2_seed83,e1_seed84,e2_seed84}.npz`、`*_vs_*.json`、`extended_*_vs_*.json`
- 导出：`runs/obb_v5/verified_e2_seed83/{baseline,candidate}/`（模型、格式日志、核验 JSON、`submission.zip`）、`compare.json`
- 汇总：`runs/obb_v5/deliverables/phase2_summary.json`、本报告 `phase2_report.md`、`deliverables/checks/`
- 脚本：`runs/obb_v5/src/{common.py,build_error_cases.py,build_lists.py,train_v5.py,check_dataloader.py,extended_metrics.py,make_summary.py}`
