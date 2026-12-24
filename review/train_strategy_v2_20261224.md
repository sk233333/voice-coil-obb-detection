# 音圈 OBB 缺陷检测：当前训练策略（v2）说明文档

> 生成时间：2026-12-24 11:30（GMT+8）
> 用途：给其他 AI / 评审者审阅、挑错、给出改进建议。**当前 v2 训练尚未启动**。
> 代码位置：`/home/wxx/my_project/bs1/scripts/{build_dataset_v2.py,train.py,export_onnx.py,verify_onnx.py,pack_submission.py}`

---

## 1. 任务与硬性约束

- **比赛**：Codabench 19009，声学音圈（speaker voice coil）表面缺陷检测，**6 类旋转框（OBB）宏平均 mAP** 评分。
- **类别与顺序（固定，不可改）**：
  | id | 名称 | 含义 |
  |---|---|---|
  | 0 | Normal_Coil | 正常线圈 |
  | 1 | Coil_displacement | 线圈位移 |
  | 2 | Left_Pad_Stray_Copper | 左焊盘杂散铜 |
  | 3 | Right_Pad_Stray_Copper | 右焊盘杂散铜 |
  | 4 | Coil_Stray_Copper | 线圈杂散铜（只贴线、不含焊盘） |
  | 5 | Coil_missing | 线圈缺失 |
- **图像**：2500×2480 BMP，文件名 `C1_xxx.bmp.bmp`；标签 `C1_xxx.bmp.txt`，每行 `class_id x1 y1 x2 y2 x3 y3 x4 y4`（四点归一化）。
- **数据划分**：原 700 张固定划分为 **train 600 / val 100**，v2 沿用同一划分，未重划。
- **评测/提交约束**：
  - 输入 `imgsz=640`（训练必须与评测一致）；batch=1、**float32、静态 shape、opset 17、不量化、不 half、不带 NMS、无自定义算子**。
  - 模型必须是 **标准 ultralytics OBB 导出的 ONNX**（输出 `[1, 11+... ]`，本数据 `[1, 11, 8400]` = 4 box + 6 cls + 1 angle），文件 ≤300 MB，六类 names 顺序正确。
  - 官方原话："格式验证采用 8.14.8 ultralytics 导出的 onnx 格式为标准核验"。**PyPI 上不存在 8.14.8**（最新 8.4.254，8.3.x 最高 8.3.253），已实测 8.4.8 / 8.4.254 与当前 8.3.200 导出的 ONNX：计算图、输入输出、opset、算子集合、节点数（356）完全一致，仅 metadata 字段有差异（8.4.x 多 `end2end='False'`、`head='OBB'`）。因此当前按"结构兼容"处理，最终用哪个版本导出待组委会确认版本号后决定（导出只需 `.pt`，不影响训练）。
  - 由此推得：**推理端增强（SAHI/TTA/集成/超分/低光增强预处理）都不能用**，所有论文思路只能落在训练端。
- **算力**：无 GPU，CPU 32 逻辑核 / 14 GB 内存；v1 实测约 125 s/epoch（batch=8, workers=4）。v2 设 105 epochs，预计 **3.5–4 小时**；patience=30 可提前停止。内存限制决定了 batch 不能大、`cache=False`。
- **时间窗**：格式验证截止 12/26 07:00，正式隐藏评测 12/26 09:00–12:00。v1 已有一版合规提交（提交 ID 1159431，`format_ok=1.0`）。

---

## 2. 数据与标注规范（v2 重标结果）

### 2.1 新标注规范（2026-12-24 全量 700 张重标完成，700/700 accepted）
- **2 / 3 类**：对应焊盘银白区域（凸包）+ 整条杂散铜线，线延伸出画面则框到画面边缘；左右语义严格对应。
- **4 类**：只贴铜线，尽量不含焊盘；若铜线本身穿过焊盘区域，窄带不可避免经过焊盘（属正常，不视为错标）。
- **0 / 1 / 5 类**：保持原标注。
- **1 类与 5 类互斥**：有 1 类（线圈位移）就不再放 5 类；5 类只用于"真实缺线圈 + 2/3/4 类杂散"的图。已清理 13 张 1+5 共存的 5 框，当前 train/val 均 **0 张共存**。
- 框生成方式：旋转框（`minAreaRect` + 像素外扩 margin，2/3 类 25 px、4 类 22 px；5 张人工复核问题图改用铜色像素走廊 + 手定折线重新生成）；已通过"逐框与 state 一致性校验"，0 错误。

### 2.2 当前最终标签分布（以 `data/labels_v2/` 为准）

| 类别 | train 框数 | train 图数 | val 框数 | val 图数 |
|---|---|---|---|---|
| 0 Normal_Coil | 299 | 299 | 11 | 11 |
| 1 Coil_displacement | 6 | 6 | 10 | 10 |
| 2 Left_Pad_Stray_Copper | 158 | 157 | 31 | 31 |
| 3 Right_Pad_Stray_Copper | 192 | 192 | 27 | 27 |
| 4 Coil_Stray_Copper | 24 | 23 | 16 | 12 |
| 5 Coil_missing | 25 | 25 | 21 | 21 |
| **合计** | **704** | **600** | **116** | **100** |

- 极度不平衡：train 中 1 类只有 **6 个框 / 6 张图**，4 类 **24 个框 / 23 张图**；0/2/3 类占主导。
- **val 与 train 分布明显不同**：val 中 1 类图占 10%、4 类图占 12%，远高于 train 的 1% 和 3.8%；且 val 1 类只有 10 个框、4 类 16 个框。**val 上 1/4 类的单类 AP 方差会很大**，`best.pt` 选择（看 val mAP50-95）可能被 0/2/3 类主导、或对 1/4 类偶然波动敏感。这是当前策略最大的客观隐忧，也是想请评审者重点讨论的点。

### 2.3 数据集状态提醒
- `data_clean_v2/` 是 09:10 生成的**旧快照**（基于重标中间版本，含已删除的旧 5 框和 5 张 bestfix 之前的框，stats 为 train 1016 图 / 各类 300/25/322/400/148/68）。
- **开训前必须重跑** `scripts/build_dataset_v2.py` 重建；按当前标签预计重建后：train **1030 图**（600 原图 + 109 过采样副本 + 48 zoom crop + 273 低光副本），val 100 图；train 框数预计 0:299 / 1:27 / 2:326 / 3:410 / 4:171 / 5:52（以实际 `stats.json` 为准）。

---

## 3. v1 基线与结果

- 权重初始化：官方 6 类预训练 `weights/yolo11n-obb-6c.pt`；数据 `data_clean.yaml`（v1 自动规则标签）。
- 配置：epochs=150、patience=40、batch=8、imgsz=640、AdamW lr0=0.001、lrf=0.01、nbs=64、mosaic=0.9、close_mosaic=15、degrees=10、translate=0.1、scale=0.3、fliplr=flipud=0、mixup=copy_paste=0、hsv_v=0.25、seed=0、amp=True（CPU 下无效）。
- 结果：best epoch **85**，val **mAP50 = 0.625，mAP50-95 = 0.490**；125 轮共约 4.34 小时。
- 问题（v2 动机）：v1 标签风格不统一（2/3 类框未含焊盘、4 类框混入焊盘等），细线与低光召回不足，稀有类样本极少。

---

## 4. v2 策略总览（v1 → v2 改动对照）

| 维度 | v1 | v2 | 目的 |
|---|---|---|---|
| 标签 | 自动规则 + 少量手改 | 全量 700 张新规范重标（旋转框贴合） | 框质量与左右语义一致 |
| 初始化 | 官方预训练 | **v1 最佳权重 `runs/obb_n/weights/best.pt`** | 迁移已有知识，减少从零收敛时间 |
| 稀有类 | 无处理 | 过采样：4 类 ×4、1 类 ×4、5 类 ×2；4 类实例 zoom crop ×2 档 | 缓解长尾、放大细线 |
| 低光 | 在线 hsv_v=0.25 | 离线 273 张低光副本（gamma 1.12–1.45、gain 0.76–0.92）+ 在线 hsv_v=0.35 | 模拟暗光/低对比，仅训练期增强、不改结构 |
| 几何 | degrees=10, scale=0.3 | degrees=12, translate=0.10, scale=0.25 | 适配斜放焊盘/斜线，同时避免细线被缩没 |
| mosaic | 0.9, close 15 | 0.5, close 30 | 减少细线被切碎缩小，后 30 轮关 mosaic 对齐验证分布 |
| 优化 | lr0=0.001, 150轮 | lr0=0.0008, 105轮, patience 30, cos_lr | 续训用更小学习率、更短周期 |
| 禁用项 | — | fliplr=flipud=shear=perspective=bgr=mixup=cutmix=copy_paste=0 | 保护左右焊盘语义与细线几何 |

---

## 5. 数据端策略细节（`scripts/build_dataset_v2.py`）

全部基于 `data/images/<split>/` 与 `data/labels_v2/<split>/`；`RNG = np.random.default_rng(0)`；输入图像统一经 DataLoader 随机增强（train.py 参数）；**所有离线副本的标签与变换几何严格一致**。

### 5.1 稀有类图像级过采样（symlink 别名 + 标签副本）
- 规则（对 train 每张图，`elif` 顺序决定优先级）：
  - 含 4 类 → 生成 3 个别名副本（原图 + 3 = ×4），标签名 `{C1_xxx.bmp}_os{k}.bmp` / `.txt`；
  - 否则含 1 类 → ×4（3 副本）；
  - 否则含 5 类 → ×2（1 副本）。
- 当前标签下：4 类 23 图 ×3 = 69 副本，1 类 5 图 ×3 = 15 副本（1 类共 6 图，其中 1 图同时含 4 类，走 4 分支，副本数同为 3，不影响数量），5 类 25 图 ×1 = 25 副本，合计 **109 个副本**；预计重建后 train 图数 = 600 + 109 + 48 + 273 = **1030**（以实际运行 `stats.json` 为准）。
- 说明：symlink 不占磁盘；随机增强（几何/颜色）在每次读取时独立采样，故别名副本并非严格重复。

### 5.2 4 类实例级 zoom-in crop（近似切片训练 / SAHI-Tiling 的训练端替代）
- 对 train 中每个 4 类框（**按实例**，不是按图）：
  - 取该框旋转矩形中心 `(rcx, rcy)` 与长边 `long_`、短边 `short_`（像素）；
  - 窗口边长 `win = clip(max(long_*1.30, short_*4.5, 620) * mult, 640, 1700)`，`mult ∈ {1.0, 1.45}` → 每实例 2 张 crop；
  - `win = min(win, min(W,H))`，窗口左上角 `(rcx-win/2, rcy-win/2)` 再 clip 到图内；
  - 裁剪后 `cv2.resize(..., (1000,1000), INTER_CUBIC)`，JPG quality 95，命名 `x4_<base>_<k>_<mult_i>.jpg`；
  - **标签重算**：保留四个角点全部落在窗口内（±1 px）的框，坐标重归一化到窗口；若目标 4 类框丢失则丢弃该 crop。
- 效果：在 640 网络输入下，细线像素相对全图训练放大约 **1.47–3.9 倍**（`win=1700` 时 640/1700 vs 全图 640/2500；`win=640` 时 1.0 vs 0.256）。
- 当前标签下：24 个 4 类实例 → 最多 48 张 crop（预计全部保留）。

### 5.3 低光近似副本（训练期光度域随机化）
- 对 train 中含 **2/3/4 类任意一类** 的原图（当前 273 张）：
  - `gamma ~ U(1.12, 1.45)`，`gain ~ U(0.76, 0.92)`；每通道同一 8-bit LUT：`out = round(255 * gain * (in/255)^gamma)`；
  - 存 `dk_<base>.jpg`（JPG q95），标签**原样复制**（光度变化不改变几何）；
  - 不使用 0/1/5 类图做低光副本（这两类主要在结构而非铜色对比，且 0/1 数量已多）。
- 依据：低光检测论文（如 arXiv:2504.12169 类 α/γ 衰减合成管线）表明训练期光度增强可提升暗光鲁棒性；评测图本身光照未知，离线副本 + 在线 hsv_v 形成覆盖。
- 风险：暗化可能压低焊盘银白区域对比度，与 2/3 类"银白+铜线"标注语义存在轻微分布偏移；副本占比约 26.5%（273/1030）是否过高需消融。

---

## 6. 在线增强（`scripts/train.py`，Ultralytics 8.3.200）

| 参数 | 值 | 说明 |
|---|---|---|
| imgsz | 640 | 必须与评测一致 |
| fliplr / flipud | **0 / 0** | 左右翻转会把 2/3 类左右焊盘对调而类别不变 → 造错标签；上下翻转同样破坏布局/光照方向 |
| degrees | 12 | 小角度旋转，适配斜放焊盘、斜线；不破坏 OBB 标注 |
| translate | 0.10 | 平移 |
| scale | 0.25 | 缩放（v1 0.30 → 0.25，防细线过细丢检） |
| shear / perspective / bgr | 0 / 0 / 0 | 剪切、透视、BGR 通道交换均破坏颜色/几何语义 |
| hsv_h / hsv_s / hsv_v | 0.005 / 0.15 / 0.35 | 铜色对色相敏感 → h 极小；v 提升到 0.35 模拟亮度变化 |
| mosaic | 0.5 | v1 0.9 → 0.5：降低细线被切碎/缩小概率；单图更多原始分辨率学习 |
| close_mosaic | 30 | 最后 30 轮关闭 mosaic 做无损微调，对齐 val/评测分布 |
| mixup / cutmix / copy_paste | 0 / 0 / 0 | 混合/复制-粘贴近乎透明细线收益低；8.3.200 的 copy_paste 仅支持分割任务，不适用 |
| erasing | 未显式设置 | 8.3.200 中仅对分类任务生效，OBB 无影响 |

---

## 7. 优化器与训练控制

| 项 | 值 | 说明 |
|---|---|---|
| 初始化 | `runs/obb_n/weights/best.pt`（v1 best，mAP50 0.625 / mAP50-95 0.490）；缺失回退 `weights/yolo11n-obb-6c.pt` | 续训迁移；`--weights` 可覆盖 |
| optimizer | AdamW | |
| lr0 / lrf | 0.0008 / 0.01 | 续训用更小初始 lr（v1 为 0.001） |
| cos_lr | True | 余弦退火到 lr0×lrf |
| weight_decay | 0.0005 | |
| warmup_epochs | 3.0 | warmup（AdamW 下 warmup_bias_lr=0.1 等默认） |
| momentum | 0.937 | AdamW β1 |
| nbs | 64 | batch=8 → 梯度累积 8 步，名义 batch=64 |
| epochs / patience | 105 / 30 | 早停监控 val fitness |
| batch / workers / cache | 8 / 4 / False | 14 GB 内存下的安全配置 |
| seed / deterministic | 0 / True | 尽量可复现 |
| amp | True | CPU 自动忽略，GPU 下混合精度 |
| pretrained | True | 加载初始化权重 |
| val / plots / save | True | 保存 best.pt、last.pt、results.csv、PR 曲线 |

训练产物：`runs/obb_v2/weights/{best,last}.pt`、`results.csv`；续训 `--resume runs/obb_v2/weights/last.pt`。

---

## 8. 导出与提交流程（训练后，与训练超参解耦）

1. `.venv/bin/python scripts/export_onnx.py --weights runs/obb_v2/weights/best.pt`
   → `submission/model.onnx`：opset=17、batch=1、static、float32、simplify、half=False、无 NMS；输入 `images [1,3,640,640]`，输出 `output0 [1,11,8400]`，六类 names 写入 metadata，约 10.3 MB。
2. `.venv/bin/python scripts/verify_onnx.py` → 16 项自检须全 PASS（输入输出形状/dtype、opset、无外部数据、无自定义算子、ONNX Runtime 可推理、类别名顺序等）。
3. `.venv/bin/python scripts/pack_submission.py` → `submission/submission.zip`，上传 Codabench。
4. **待确认**：若组委会坚持某一 ultralytics 版本核验，改用该版本重导 ONNX 即可（只需 `.pt`，不影响训练与指标）；8.4.8/8.4.254 已验证可正常导出并可加载现有 ONNX 推理。

---

## 9. 论文依据（详见 `review/paper_survey_20261224.md`）

- 无音圈 OBB 公开论文；最接近的是焊缝/叶片裂纹/PCB/钢带 OBB 缺陷检测与通用 OBB/小目标/长尾/低光方法。
- 对应关系：
  - 4 类 zoom crop ← SAHI（ICIP 2022, arXiv:2202.06934）/ Tiling（CVPRW 2019）的"高分辨率切片训练"思想，转移到训练端；
  - 稀有类过采样 ← E-IRFS（arXiv:2503.21893，长尾指数重采样）；Simple Copy-Paste（CVPR 2021）因 OBB 实现限制未采用；
  - 低光副本 ← 低光检测光度增强（arXiv:2504.12169 等）；Retinexformer（ICCV 2023）仅作背景，未引入网络；
  - mosaic/close_mosaic、AdamW+cos、warmup、小角度旋转等 ← YOLO 系列与焊缝/PCB 改进工作中的通用配方；
  - 未采用：KLD（NeurIPS 2021）/GWD（ICML 2021）损失、Strip R-CNN（arXiv:2501.03775）条带卷积、P2 头、SPD-Conv、注意力、蒸馏/集成、伪标签——受 CPU 训练预算、官方"标准 ultralytics 导出"约束与推理端禁增强限制。

---

## 10. 已知风险与待讨论问题（请重点评审）

1. **val 极稀缺类高方差**：val 1 类 10 框 / 4 类 16 框；单类 AP 抖动大，`best.pt` 按 val fitness 选可能不稳。是否应改为在 val 上做分层/多阈值平均，或固定训练轮数取最后 N 轮平均权重（SWA/EMA）？
2. **稀有类仍严重不足**：train 1 类仅 6 图、4 类 23 图；×4 后 1 类有效图 30 张（含低光/原图叠加），是否应对 1 类进一步 ×8 或对 1/4 类做更强几何/颜色变体？还是引入实例级指数加权（按实例数而非按图数重采样，避免含多类图被重复计数）？
3. **过采样优先级**：`4 > 1 > 5` 的 elif 顺序使同时含 4 的图只按 4 类分支处理；是否应改为按类别独立累加副本（一张图可同时因 4、1、5 类获得多份）？
4. **低光副本占比与强度**：273/1030 ≈ 26.5%，gamma 最高 1.45 + gain 0.76 可能过暗；是否需要降低比例/强度，或对 2/3 类银白焊盘区域做亮度保护？
5. **zoom crop 参数**：`max(long*1.30, short*4.5, 620)` 与 640–1700 窗口上限是否合理（当前 24 实例 → 48 图，占 4.6%）；是否需要同时对 1 类（6 图）也做 crop？crop 图 resize 到 1000 后训练再缩到 640，是否直接输出 640 更匹配评测尺度？
6. **mosaic=0.5 与 close_mosaic=30**：在仅 600 张原图 + 续训 105 轮的设置下是否足够；是否应进一步降低 mosaic 到 0.3？
7. **续训 lr**：从 v1 best 继续用 lr0=0.0008（约 v1 的 0.8×）是否过大导致遗忘；是否应先短 warmup 或更低 lr0=0.0005？
8. **数据泄漏/划分**：zoom crop 与低光副本只从 train 生成，val 保持干净；但 val 与 train 分布差异（见 2.2）意味着 val 指标未必代表隐藏测试集，是否需要从 train 划 mini-val 或做 k-fold 交叉验证？
9. **评测端限制**：SAHI/TTA/低光预处理/集成均不可用；是否接受"只在训练端增强"的现状？
10. **版本核验**：官方 8.14.8 版本号存疑，需确认；在确认前是否先以 8.3.200 产出、后续仅重导 ONNX？

---

## 11. 复现命令与文件清单

```bash
cd /home/wxx/my_project/bs1
# 1) 先重建数据集（label 已更新，必须先跑）
.venv/bin/python scripts/build_dataset_v2.py
cat data_clean_v2/stats.json

# 2) 启动 v2 训练（后台/前台均可；CPU ~2min/epoch，105 轮约 3.5-4h）
.venv/bin/python scripts/train.py            # 默认: runs/obb_v2, 从 runs/obb_n/weights/best.pt 初始化
# 续训： .venv/bin/python scripts/train.py --resume runs/obb_v2/weights/last.pt

# 3) 导出 / 验证 / 打包
.venv/bin/python scripts/export_onnx.py --weights runs/obb_v2/weights/best.pt
.venv/bin/python scripts/verify_onnx.py
.venv/bin/python scripts/pack_submission.py
```

| 文件 | 作用 |
|---|---|
| `scripts/build_dataset_v2.py` | 构建 `data_clean_v2/`、`data_clean_v2.yaml`、`stats.json` |
| `scripts/train.py` | v2 训练入口（所有策略超参均命令行可覆盖） |
| `scripts/export_onnx.py` / `verify_onnx.py` / `pack_submission.py` | 导出合规 ONNX、16 项自检、打包提交 |
| `data/labels_v2/{train,val}/` | 最终标签（train 600 / val 100，704 / 116 框） |
| `review/reannotate_state.json` | 700 项标注状态（终态 700 accepted） |
| `review/paper_survey_20261224.md` | 论文调研与策略映射依据 |
| `submission/model.onnx`、`submission/submission.zip` | 当前合规提交（v1 权重，8.3.200 导出，提交 ID 1159431） |

**当前状态一句话**：v2 数据集脚本与训练脚本已就绪但**尚未重建、尚未启动训练**；现有 `data_clean_v2/` 为旧快照；v1 提交 1159431 仍有效（format_ok=1.0）。
