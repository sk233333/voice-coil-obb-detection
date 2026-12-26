# 来源与合规登记表（source_registry）

**项目**：Codabench 19009 音圈表面缺陷旋转目标检测（6 类 OBB）
**登记日期**：2026-12-26（赛后归档）
**适用范围**：本项目最终提交物、训练/蒸馏依赖的开源代码与预训练权重、以及赛后接收的第一名权重。

> 结论先行：**本队最终提交的 `model.onnx` 全部由本队自训练权重构成，不含任何第一名权重或外部训练数据**；第一名权重仅存放在隔离目录 `archive/external/first_place/`，严格用于赛后只读复盘研究，未参与训练、蒸馏、权重汤/嫁接、ONNX 导出或任何提交包。

---

## 一、本队最终提交物与来源链条

### 1.1 冻结产物

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `archive/final_submission/model.onnx` | 10,838,845 B | `50a7671c74116db8d049e2b3a05c2aabee28695aac5b61726b5d025d5fe097d2` |
| `archive/final_submission/submission.zip` | 9,896,733 B | `6080103f1972e988556f0ff364050a3242121a7ed569f21b725b8ed85aba952a` |
| `archive/final_submission/val_predictions_onnx.npz` | 26,862 B | `cc767cde436a5a18722723d4b720b9ff71112b41b43d232f5cece4f1c1aec239` |

- 最终 ONNX：YOLO11n-OBB 原生单模型，2,662,677 参数，FP32，opset 17，输入 `images [1,3,640,640]`，输出 `output0 [1,11,8400]`，356 节点，无 NMS、无 TopK/MoE 分支、无自定义算子、无外部权重。
- 最终 ZIP：根目录仅含一个 `model.onnx`，解压字节与上表 ONNX 一致（SHA-256 已核对）。
- 后处理/其他来源：**无 TTA、无外部检测框、无测试集伪标签、无外部数据**。

### 1.2 权重谱系（均为本队训练或本队已有权重）

| 环节 | 文件 | SHA-256 | 来源/说明 |
|---|---|---|---|
| 通用预训练基座 | `weights/yolo11n-obb.pt` | `b62898ebf38940ca4df323863e45ee9d84a1a46d5d11ebdde529fb33aa9f3a32` | Ultralytics 官方 DOTA 通用权重（AGPL-3.0） |
| 6 类初始化基座 | `weights/yolo11n-obb-6c.pt` | `133cd833498d6f24f3dfdb581695c7787f2d3a73d0f214bdd5ed42465b4e0880` | 本队用官方权重改 6 类头所得 |
| 起点权重 | `runs/obb_morning_soup/u6_r2_best.pt` | `970527c2314b4b1b7be9a39d33ba619999d2fdd127605c7fc80f85d198b1506f` | 本队公开数据训练 + 同源模型汤 |
| 蒸馏教师（s） | `runs/obb_v10_night/refine_s_transfer_06/weights/best.pt` | `86762fe5a694257aae846096fe02c26c0919aba232f0aa6e2b1835f2d991fafe` | 本队用官方 YOLO11s-OBB 通用权重微调的 6 类教师 |
| 蒸馏学生（n） | `runs/research_methods/runs/kd_n2_s18_e16/weights/epoch10.pt` | `5e016b3c5afcce4cecf2a928365e3dd1c91659964f82e4433bfae4223b5ff762` | 本队 LD-DFL 蒸馏（u6 + s 教师，16 轮） |
| 蒸馏学生（n） | `runs/research_methods/runs/kd_n2_s18_e16/weights/epoch14.pt` | `d25417ebd1fde7884b285678b45c88e28fd66e5ad03f7d6cf33e6b1380237e3e` | 同上 |
| 52.85% 原生汤 | `runs/research_methods/soups/e16/r_top2_u6_65.pt` | `eae22e9bb47d96ad4ab2c31041f46a839155c51fb21d4bdcb6ca60d717e97878` | `0.65×mean(e10,e14) + 0.35×u6`，官方 `format_ok=1.0` 同源包 |
| class 2 嫁接供体 | `runs/research_methods/runs/fusion_pcopy/weights/epoch6.pt` | `efece0a7593f8decbabd494fb0ec008dc812793ec668753630aca51b2c6a7a51` | 本队 Polar Copy-Move 数据训练 |
| 53.14% 嫁接基座 | `runs/research_methods/soups/graft/best_graft_v2.pt` | `5c64cf67e8ab9d2e0401f864271290aa08a4b37ea91e2a1cfd65853777751a62` | 在 52.85 基座上嫁接 class 2 分类末层通道（195 参数） |
| 最终 PT | `runs/research_methods/soups/graft/best_boost_final.pt` | `e8b4daf05a929b768979f9ee18e43bd7725863315121625b1c3165001a3aa073` | 70% 嫁接基座 + 30% mean(e10,e14)，锁定 class 2 通道 |

- 最终 ONNX 由 `best_boost_final.pt` 用 Ultralytics `8.3.200` 标准导出（`simplify=True, opset=17, dynamic=False, nms=False`），经 16 项自检全部 PASS。
- 训练数据：仅组委会公开 600 张训练图 + 100 张调参图（自标注），未使用外部音圈/扬声器/铜线圈缺陷数据集，未使用隐藏测试集。
- 训练/调参期间未接触、未加载、未混合任何第一名权重。

---

## 二、开源代码、方法与通用预训练模型

| 名称 | 来源/版本 | License | 使用内容 | 是否改变最终 ONNX 结构/权重来源 |
|---|---|---|---|---|
| Ultralytics YOLO | `8.3.200`（本地 `.venv`） | AGPL-3.0 | 模型定义、训练、验证、ONNX 导出、推理框解码 | 是（模型框架）；权重全部为本队训练 |
| PyTorch / torchvision | `2.4.1+cu124` / `0.19.1` | BSD-3-Clause | 训练与推理 | 否 |
| ONNX / ONNX Runtime / onnxslim | `1.17.0` / 本地 `.venv` 版本 | Apache-2.0 / MIT | 图导出、合法性检查、CPU 推理评测 | 否（仅导出/评测） |
| OpenCV / NumPy | 本地 `.venv` 版本 | Apache-2.0 / BSD-3-Clause | 图像读取、四点几何、多边形 IoU | 否 |
| YOLO11n-OBB / YOLO11s-OBB 通用预训练权重 | Ultralytics 官方发布（DOTA 预训练） | AGPL-3.0 | n 起点与 s 教师初始化 | 是（通用初始化，再经本队数据微调） |
| Ultralytics `angle_loss` | Ultralytics 源码参考 | AGPL-3.0 | 训练侧角度损失参考（`obb_loss_patch.py`），未影响导出图 | 否 |
| MMRotate KLD 公式 | https://github.com/open-mmlab/mmrotate （Apache-2.0，2026-12-26 快照） | Apache-2.0 | 训练侧二维高斯 KLD 闭式公式参考，本队独立实现并混合 ProbIoU | 否 |
| LD 定位蒸馏 | https://github.com/HikariTJU/LD （Apache-2.0，2026-12-26 快照） | Apache-2.0 | 借鉴 DFL 分布蒸馏、温度 `T=10` 与正样本掩码思想，本队独立实现 `ld_dfl_distill.py` | 否 |
| Model Soups | https://github.com/mlfoundations/model-soups （方法/论文 ICML 2022） | 方法公开 | 同架构微调权重平均，本队脚本实现 | 否（权重空间平均，图结构不变） |
| EQL v2 / Seesaw Loss | CVPR 2021 / arXiv:2008.10032（论文思想） | 公开研究 | 稀有类困难负样本降权思想，本队静态权重实现 | 否 |
| Polar Copy-Move 增强 | 本队自研脚本/数据配置 | 本项目自研 | 对 class 2/3/4 稀有细线目标做极坐标局部复制增强；训练数据增强，不改变推理图 | 否（仅训练数据侧） |

**未使用项**：未使用任何第三方训练好的音圈/铜线检测权重；未使用外部数据集；未使用需要额外授权或带有限制条款的商业模型；未使用第一名权重进行任何形式的训练或蒸馏。

---

## 三、第一名权重（外部，仅赛后研究）

### 3.1 来源与授权边界

- **提供者**：用户转发自比赛群聊/第一名团队（微信文件目录 `.../xwechat_files/.../2026-12/`）。
- **接收时间**：2026-12-26 约 20:22（赛后）。
- **材料**：`submission1_three_experts_weights.zip`、`submission2_four_experts_weights.zip`，以及群聊 `README.md`（保存为 `README_group.md`）。
- **使用许可**：用户明确指示“第一名权重只用于赛后复盘研究，不能再当自己的提交包”。随包 README 未授予再分发、再训练或二次提交许可；本队按最严格边界处理。
- **归档位置**：`archive/external/first_place/`（本地隔离，不进 Git）。

### 3.2 包与权重的 SHA-256

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `submission1_three_experts_weights.zip` | 54,366,322 B | `42e2699a935771dc832dd8ac89b946bc47ec617cdd37f4561a2357424c0260d5` |
| `submission2_four_experts_weights.zip` | 93,237,762 B | `d516ddb21d47b03f94ca6bdaf0a6fa991295a876b5a4aba77fb4fa399bb76606` |
| `submission1_three_experts/weights/base.pt` | 19,711,176 B | `f4ddb96e9bd8cf58d067a115eadec1fd0ec03c08277dcf3c6ec85bd117a9ba97` |
| `submission1_three_experts/weights/fine.pt` | 19,709,320 B | `da2dc6d9de4b67cd1dabd6c79ac0c5a4ea5d8c12376075275b4688f98f733d3b` |
| `submission1_three_experts/weights/refine.pt` | 19,708,488 B | `ab94873b34806e70ad8ffefbd49af540f053dac2b6df6920c4d2e66d0f7f1e04` |
| `submission2_four_experts/weights/base.pt` | 19,711,176 B | `f4ddb96e9bd8cf58d067a115eadec1fd0ec03c08277dcf3c6ec85bd117a9ba97` |
| `submission2_four_experts/weights/fine.pt` | 19,709,320 B | `da2dc6d9de4b67cd1dabd6c79ac0c5a4ea5d8c12376075275b4688f98f733d3b` |
| `submission2_four_experts/weights/refine.pt` | 19,708,488 B | `ab94873b34806e70ad8ffefbd49af540f053dac2b6df6920c4d2e66d0f7f1e04` |
| `submission2_four_experts/weights/coil_expert_11m.pt` | 42,177,626 B | `98d12c40fac0227cd392636a2a86f121d43c7fffea50d99f39a637590acbe14d` |

- 与两份包内 `manifest.json` 的 SHA-256 逐项核对，全部 `match=true`；完整清单另见 `archive/external/first_place/SHA256SUMS.txt`。
- 结构：`base/fine/refine` 为 YOLO11s-OBB（9.72M 参数，FP16 `.pt`），`coil_expert_11m` 为 YOLO11m-OBB（20.91M 参数，FP16 `.pt`）；6 类，顺序与官方一致，`reg_max=16`。
- 其官方提交的 ONNX 本体未提供；公开成绩（群聊 README/截图）：三专家 `mAP50-95=0.4424, mAP50=0.7145`，四专家 `mAP50-95=0.4554, mAP50=0.7422`，本队未能独立核验。

### 3.3 本队实际执行的最小操作（只读）

1. 复制/解压、SHA-256 校验、`torch.load` 读取 metadata/类别/参数量，未写回权重文件。
2. 以官方 `imgsz=640, conf=0.001, iou=0.7, max_det=300, batch=1` 在本地 100 张 val 上做只读推理与按类掩码集成复现，产物只写入 `archive/logs/`。
3. 产物仅用于 `postmortem.md`、`model_comparison.md` 与 `metrics_comparison.json`；**未运行任何导出脚本，未生成提交包，未用于训练/蒸馏/汤/嫁接/伪标签**。

**禁止事项（已遵守）**：禁止混入本队任何训练/提交权重；禁止二次训练/微调；禁止导出 ONNX 或打包提交；禁止上传平台或对外再分发。

---

## 四、合规与 Git 边界

- 最终提交包 `submission.zip` 根目录仅一个 `model.onnx`，≤300 MB（9.44 MB），无外部权重/自定义算子/NMS，已通过 16 项自检；与已获官方 `format_ok=1.0` 的 52.85 包图结构一致（356 节点）。
- 所有模型权重、ONNX、ZIP、原始图片、预测缓存、叠图均不进入 Git。
- Git 仅提交：复盘报告 `archive/reports/{postmortem,model_comparison}.md`、对比指标 `archive/reports/metrics_comparison.json`、本登记表 `archive/reports/source_registry.md`。
- 本登记表可与 `archive/final_submission/FREEZE_RECORD.md`、`archive/external/first_place/SOURCE_AND_HASHES.md` 交叉核对。
