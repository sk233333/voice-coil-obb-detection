# 音圈表面缺陷旋转目标检测（YOLO11n-OBB）

面向 Codabench 音圈表面缺陷检测比赛的六类旋转框（Oriented Bounding Box, OBB）检测项目。覆盖规则预标注、人工复核与全量重标、长尾与低光训练策略、难例微调、权重插值、凸四边形多边形指标评测，以及标准 ONNX 导出、自检和提交打包。

> **状态快照（2026-12-24）**：v1 合规提交已通过平台格式验证（提交 ID `1159431`，`format_ok=1.0`）；本地多边形评测的稳健候选来自 v4 全图难例微调。仓库默认私有保存，图像、模型权重和二进制提交包不进入 Git 历史。

## 1. 任务与硬性约束

- **比赛平台**：Codabench 竞赛 `19009`，6 类宏平均 mAP。
- **固定类别顺序**：
  1. `Normal_Coil`（0）
  2. `Coil_displacement`（1）
  3. `Left_Pad_Stray_Copper`（2）
  4. `Right_Pad_Stray_Copper`（3）
  5. `Coil_Stray_Copper`（4）
  6. `Coil_missing`（5）
- **图像与标注**：原图约 `2500×2480` BMP；标签为 YOLO-OBB 四点归一化格式 `class_id x1 y1 x2 y2 x3 y3 x4 y4`。官方公开数据 700 张，固定划分为 train 600 / val 100；两组存在同名但内容不同的图片，必须分目录保存。
- **模型导出约束**：标准 Ultralytics OBB 单模型；FP32；batch 1；静态输入 `[1, 3, 640, 640]`；输出 `[1, 11, 8400]`；opset 17；不量化、不带 NMS、不含自定义算子；文件不超过 300 MB；ZIP 根目录仅含 `model.onnx`。
- **本地时间窗记录**：格式验证截止 **2026-12-26 07:00（GMT+8）**；正式隐藏评测 **2026-12-26 09:00–12:00（GMT+8）**。

## 2. 实验结果与候选选择

下表主口径为在 100 张公开调参图、116 个自研复核标注上计算的原图**凸四边形多边形宏平均 mAP**（置信度下限 0.001、旋转 NMS IoU 0.7、`max_det=300`、ONNX Runtime CPU 推理）。它是本地调参指标，不等同于官方隐藏集成绩。

| 方案 | 多边形 mAP50 | 多边形 mAP50–95 | 结论 |
|---|---:|---:|---|
| 本轮起点 v2 | 55.72% | 39.49% | 全量重标后的起点基线 |
| v3A 上轮裁图 | 53.22% | 39.88% | 区间跨 0，收益不稳定 |
| v2 / v3A / v3B 权重平均 | 55.56% | 40.26% | 小幅提升 |
| 末层微调 | 54.41% | 40.69% | 小预算对照有效 |
| 全图难例微调，seed 83 | 56.30% | 41.46% | 相对 v2 +1.97，优先发布候选 |
| 全图难例微调，seed 84 | 56.74% | 41.69% | 复核种子趋势一致 |
| 旧权重与难例模型 1:1 插值，seed 83 | 63.62% | 42.88% | 总分高但类别退步与模板重合风险明显 |

候选取舍说明：

- **优先候选：全图难例微调 seed 83**。两种子结果一致，去重模板子集上仍相对 v2 提升 2.41 个百分点。
- **插值方案仅作备选**。其增益主要来自左焊盘，且验证集中部分四点标注与训练模板完全重合；在去除重合模板的 83 张图上相对 v2 仅 +0.67 个百分点（95% 区间 `-3.28` 至 `+3.49`），右焊盘与线圈杂散铜同时退步。
- 赛事文档提及的导出参考版本 `ultralytics 8.14.8` 在 PyPI 中不存在；本仓库使用可复现的 `8.3.200` 导出。已实测 `8.4.8` / `8.4.254` 与其计算图结构一致，仅 metadata 字段略有差异，仍需以组委会最终确认为准。

完整方法与逐类结果见 [v4 实验报告](runs/obb_v4/实验报告.md)，下一轮执行方案见 [v5 训练交接](review/下一轮优化训练交接.md)。

## 3. 仓库结构

```text
.
├── cfg/                         # 六类 YOLO11n-OBB 网络配置
├── data/labels_v2/              # 复核后的公开图像四点标签（不含原图）
├── data*.yaml                   # 数据集配置（使用相对项目根目录的 path）
├── review/                      # 标注规范、策略说明、论文调研与训练交接文档
├── runs/
│   ├── obb_v4/                  # 精选实验脚本、方法与对比 JSON、完整实验报告
│   └── obb_v5/                  # 当前审计与错例分析脚本快照
├── scripts/                     # 数据下载、预标注、重标、训练、导出、验证、打包脚本
├── submission/                  # 本地导出与打包目录（二进制被 Git 忽略）
├── tools/annotator/             # 本地标注复核 Web 工具
├── annotation_hints.csv         # 规则筛图辅助提示
└── requirements.txt             # 核心依赖与预训练权重来源记录
```

## 4. 环境安装

实测环境为 Ubuntu 22.04、Python 3.10.12、CPU 32 逻辑核 / 14 GB 内存。CPU 机器可按下面方式创建环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install \
  torch==2.4.1+cpu torchvision==0.19.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install \
  ultralytics==8.3.200 onnx==1.17.0 onnxslim==0.1.101 \
  onnxruntime numpy opencv-python matplotlib scipy pillow
```

官方通用预训练权重来源（DOTAv1，AGPL-3.0）：

```bash
mkdir -p weights
curl -fL -o weights/yolo11n-obb.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt
python scripts/init_six_class.py
```

## 5. 数据准备与标签检查

以下命令均假定当前工作目录为仓库根目录：

```bash
# 下载并分别解压 train / val（压缩包约 5.35 GB，解压建议预留 15 GB 以上空间）
python scripts/download_data.py --split all --extract

# 检查图像对应目录并构建 v2 增强数据集（会重建 data_clean_v2/）
python scripts/build_dataset_v2.py
```

- 仓库附带的是 `data/labels_v2/{train,val}` 复核标签（train 600 图 704 框，val 100 图 116 框）。
- `scripts/check_labels.py` 检查早期标签目录 `data/labels/{train,val}`；若要检查随仓库提供的 `labels_v2`，可将脚本中的目录名临时改为 `labels_v2`。
- 标注口径：`2/3` 类覆盖对应焊盘银白区与整条杂散铜线；`4` 类只贴铜线；`1` 与 `5` 互斥，不左右翻转图像，避免改变左右焊盘语义。

## 6. 训练、评测与提交

### 6.1 训练

```bash
# v2 策略入口：默认从 runs/obb_n/weights/best.pt 初始化；若不存在则回退 weights/yolo11n-obb-6c.pt
# 显式指定初始化权重更稳妥：
python scripts/train.py --weights weights/yolo11n-obb-6c.pt --name obb_v2

# v4 全图难例微调的固定实验配置与运行方式见 method.md（输出目录固定，复跑前请更换或清理旧输出目录）
# 文档：runs/obb_v4/native/method.md
```

训练增强参数与防错标规则详见 [v2 训练策略](review/train_strategy_v2_20261224.md)。

### 6.2 多边形口径评测

评测脚本默认读取本地的冻结验证配置与图片；克隆仓库后需先按第 5 节准备 `data/images/val` 与 `data/labels_v2/val`：

```bash
export YOLO_CONFIG_DIR="$PWD/runs/runtime"
export YOLO_OFFLINE=true

python runs/obb_v4/polygon_eval/evaluate.py predict \
  <baseline.pt> runs/eval/baseline.npz
python runs/obb_v4/polygon_eval/evaluate.py predict \
  <candidate.pt> runs/eval/candidate.npz
python runs/obb_v4/polygon_eval/evaluate.py compare \
  runs/eval/baseline.npz runs/eval/candidate.npz \
  --samples 2000 --seed 17
```

### 6.3 导出、16 项自检与打包

```bash
python scripts/export_onnx.py --weights <candidate.pt>
python scripts/verify_onnx.py --model submission/model.onnx
python scripts/pack_submission.py
```

`verify_onnx.py` 会检查大小、opset、输入输出形状与类型、外部权重、自定义算子、六类名称顺序、`task=obb`、ONNX Runtime 实际推理及 NaN/Inf。随后将 `submission/submission.zip` 上传到 Codabench 格式验证阶段，确认 `format_ok = 1.0`。

## 7. 本地标注复核工具

`tools/annotator/` 提供基于 Python 标准库与本地 HTTP 服务的复核页面：

```bash
python tools/annotator/server.py
```

启动前请阅读 `tools/annotator/server.py` 中的默认端口和数据目录参数。复核状态与图片不会自动上传或提交到 Git。

## 8. 项目管理

本项目使用钉钉「AI 项目管理」模板跟踪 5 类关联信息：项目、任务、里程碑、风险与周报，配合甘特图、状态看板、风险着色、逾期预警和复盘摘要。当前管理重点：

1. 报名审核状态与组委会版本答疑必须在格式验证截止前闭环；
2. 所有候选必须同时报告全量调参集、去模板子集与双随机种子结果，避免只看调参集最高分；
3. 新实验必须保存数据清单、配置、固定轮次检查点和多边形评测 JSON，未通过晋级线的方案不替换已验证提交。

模板入口：[钉钉 AI 项目管理模板](https://alidocs.dingtalk.com/i/nodes/bva6QBXJwO2enMqNIpBrgX5LJn4qY5Pr)

## 9. 数据与第三方许可说明

- 本仓库不包含比赛原始图像；使用官方数据时请遵守 Codabench 赛事数据条款。
- Ultralytics 代码与预训练资产遵循 AGPL-3.0；第三方论文方法仅为训练策略的工程适配，各出处见实验报告与论文调研文档。
