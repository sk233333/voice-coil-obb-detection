# 音圈 OBB 缺陷检测：相关论文与相似训练管线调研

日期：2026-12-24（状态：仅调研，未启动训练）

## 0. 一句话结论

没有找到"音圈/杂散铜 OBB 检测"的直接公开论文；最接近的是 **PCB/钢带/焊缝/风电叶片裂纹的旋转框缺陷检测** 和 **遥感 OBB 小目标/长尾检测** 两大支。相似任务的通用训练管线是：
**高分辨率切片/裁剪训练 → 稀有类按实例重采样 → 目标级 Copy-Paste → 低光/退化合成增广 → 保持 OBB 语义的几何增广 → 预训练权重初始化 + 余弦退火 + close_mosaic 收尾**；想继续提分再改细长卷积模块/角度损失。本次比赛评测端固定 `imgsz=640, conf, iou, NMS`，所有**推理端**技巧（SAHI 推理、TTA、模型集成、超分预处理）都无法使用，只能吸收其**训练端**做法。

---

## 1. 与赛题最相似的工作（可直接参考）

| 论文/专利 | 场景 | 关键做法 | 结果 | 对我们的可迁移点 |
|---|---|---|---|---|
| 改进 YOLOv11-OBB 的焊缝识别算法（焊接学报 2026, 47(7):84-94, DOI:10.12073/j.hjxb.20250613001） | 细长焊缝 OBB（长宽比 >10:1，角度 -45°~90°） | OBB-RLSCD 检测头（水平空洞率 (1,3)、垂直 (3,1) 双分支抓长轴）、ADown 下采样、C3k2 动态卷积、PIoU 损失 | mAP 87.1（基线 YOLOv11n-OBB 83.2），参数 5.2M | 与细铜线（长宽比极大、方向任意）形态最像；但改头/改 backbone 成本高，适合后续迭代 |
| BD-YOLO（航空发动机孔探叶片损伤，2026, DOI:10.16356/j.2097-6771.2026.02.013） | 任意方向、细长损伤 OBB | CSRFEM 小目标感受野增强、SimBiFPN、专用小目标检测头 | mAP50 98.6 / mAP50-95 63.3 | "细长损伤背景干扰大" 与杂铜线一致；证明细长 + 旋转任务需要定向多尺度特征 |
| 基于 YOLOv8-OBB 的工业纯铁金相试样缺陷检测（CN119831964A, 2025） | 金相表面缺陷 OBB | 滑动窗口切片、DynamicConv、SimAM、微小目标头、NEFPN | mAP 82.9% | 滑动窗口切片 + OBB 训练，和我们的 zoom crop 思路一致 |
| 基于 YOLOv8-PCB 的印制电路板缺陷检测（激光与光电子学进展 2025, 62(4):87-96, DOI:10.3788/LOP241218） | PCB 微小/不规则缺陷 | WIoUv3、浅层小目标检测头、ADown、动态上采样 | mAP 98.37% | PCB 微缺陷 + 小目标头 + 损失优化；工程上小缺陷分类回归平衡 |
| 基于改进 YOLOv11-OBB 的风电叶片缺陷检测系统 | 细长裂纹、方向多变 | BiFormer 注意力、C3、SPPFCSPC、SIoU | 精度 95.8%，32ms/帧 | 细长裂纹 + OBB；注意力对弱纹理裂纹有效 |
| GROOVE-YOLO（电表铅封螺钉旋转检测，2025） | 微小旋转目标 | 增加 P2 头、删 P5、BiFPN、全局注意力 | mAP50 95.7%（+13.5/17.1 P/R） | 如果目标在 640 下只有十几像素，P2 头值得；我们的细线属于"细"而非"小"，慎用 |
| VSP-YOLO（PCB 微小缺陷，IEEE ICCSNT 2024, DOI:10.1109/ICCSNT62291.2024.10776686） | PCB 微小缺陷 | VSConv（RepVGG+SPD）、SPSA 注意力、删除大目标头 | mAP50 97.9 / 50-95 62.14 | SPD 保留空间细节对小缺陷有效；删大目标头可减参数 |
| GCHS-YOLO（钢表面缺陷，IEEE Access 2024, DOI:10.1109/ACCESS.2024.3516932） | 钢表面小缺陷 | GFPN、CA、Haar 小波下采样、SPDConv | mAP50-95 +4.4% | 噪声/滤波鲁棒性 + 小缺陷下采样保持细节 |
| YOLOv8s-BISW（不锈钢管表面缺陷） | 反光金属表面、小裂纹 | Gamma + CLAHE 预处理、BiFPN、SGE 注意力、WIoU | mAP 0.979 | 金属反光/光照不均场景的预处理一栏；但评测端固定预处理，只能训练增广模拟 |
| SDIA-net（USB 表面弱缺陷，Measurement 2025） | 2448×2048 工业图、弱对比、小缺陷 | SPD-Conv、Dysample、iRMA 注意力 | mAP 55.1（+3.2 SOTA） | 分辨率与我们的 2500×2480 最接近；弱缺陷（低对比细线）设定一致 |
| ESRPCB（PCB 微小缺陷，EAAI 2025） | 低分辨率小 PCB 缺陷 | 边缘引导超分 EDSR + 集成学习 | mAP50 0.977 | 集成与超分在"推理端固定"的比赛里用不上，仅说明数据分辨率不足是核心瓶颈 |

### 通用 OBB / 小目标 / 长尾 / 低光（方法源头）

| 论文 | 出处 | 核心结论 | 对本次的用法 |
|---|---|---|---|
| SAHI: Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection | ICIP 2022, arXiv:2202.06934 | 训练/推理都切重叠 patch；SF+SAHI 对 FCOS/VFNet/TOOD AP 累计 +12.7/13.4/14.5 | 推理端不可用；训练端切片（我们 v2 的 4 类 zoom crop）就是其 SF 思想 |
| The Power of Tiling for Small Object Detection | CVPRW 2019 | 高分辨率小目标检测：训练和推理都用 tiling 有效 | 同上，训练端可扩展到 2/3 类细线 |
| Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation | CVPR 2021, arXiv:2012.07177 | 随机把实例像素粘贴到其他图；低数据量 +10 AP、高数据量 +5 AP，对 LVIS 稀有类大幅提升；与伪标签可叠加 | 稀有类（1/4/5 类）最值得补的训练增广；需自己实现 OBB 旋转贴图与标签重算 |
| Strip R-CNN: Large Strip Convolution for Remote Sensing Object Detection | arXiv:2501.03775（2025） | 正交大条形卷积抓高长宽比目标；strip head 解耦定位并辅助角度回归；DOTA-v1.0 82.75 mAP | 细铜线的结构级方案；改 backbone 需重训，本次时间不够，留作后续 |
| Learning High-Precision Bounding Box for Rotated Object Detection via KLD | NeurIPS 2021（Yang et al.） | 旋转框→2D 高斯，KLD 回归损失；高长宽比下自适应放大角度梯度、尺度不变 | 细长框角度误差极敏感，KLD/GWD 类损失比 SmoothL1 更合适；ultralytics OBB 已用 ProbIoU 近似，换损失需改源码 |
| Rethinking Rotated Object Detection with Gaussian Wasserstein Distance Loss | ICML 2021（Yang et al., PMLR 139） | GWD 损失，缓解旋转边界不连续 | 同上；可作为 KLD 的备选 |
| PIoU Loss: Towards Accurate Oriented Object Detection in Complex Environments | ECCV 2020 | 像素级 IoU 近似，缓解旋转框求交困难 | 焊缝 OBB 论文用它做细小长条回归 |
| Exponentially Weighted Instance-Aware Repeat Factor Sampling (E-IRFS) | arXiv:2503.21893（2025） | 在 YOLOv11 上用指数加权实例感知重采样治长尾；比 RFS/IRFS 好，稀有类 +22%，轻量模型收益更大 | 和我们 v2 的稀有类过采样同方向；建议按"实例数"而非"图数"做指数加权 |
| SimLTD | arXiv:2412.20047（NeurIPS 2024） | 头类预训练 → 尾类迁移（冻结 backbone 只调 head）→ 平衡微调 | 1/4/5 类极少时可做小规模稀有类微调（但 CPU 时间有限） |
| Towards a General-Purpose Zero-Shot Synthetic Low-Light Image and Video Pipeline | arXiv:2504.12169（2025） | 用 x_d = α·x_c^(1/γ) 做亮度/伽马衰减 + 物理噪声模型合成低光；训练 YOLOv11n 检测 AP50-95 最高 +62% | 与 v2 的"gamma+gain 低光副本"同源；论文提醒要加噪声才真实 |
| DarkVision: A Benchmark for Low-light Image/Video Perception | arXiv:2301.06269 | 多照度、亮暗配对低光检测 benchmark；低光下检测显著退化 | 说明低光增广必要；也提示低光+小目标更易漏检 |
| Zero-DCE（CVPR 2020）/ Retinexformer（ICCV 2023, arXiv:2303.06705） | 低光图像增强 | 零参考曲线估计 / 单阶段 Retinex Transformer；Retinexformer 作为预处理器提升 ExDark 夜间检测 | 评测端固定预处理，不能把增强网络堆到 ONNX 前面；只在训练端做增广 |
| 小目标检测：一项综合调查 | arXiv:2503.20516（2025） | 综述 2024-2025 Q1 期刊：多尺度、注意力、超分、合成数据、蒸馏 | 选型索引用 |

> 未找到公开的"音圈/扬声器音圈 OBB 缺陷检测"论文；音箱相关检索只命中振动/声学检测专利（CN121857598A、CN115103285B），与视觉 OBB 任务不直接可比。

---

## 2. 相似任务一般怎么训练（训练管线拆解）

1. **数据准备与采样**
   - 全图训练 + 局部切片/裁剪训练混合（SAHI-SF、tiling、金相专利滑动窗口）。本地验证常用干净 100 张、按宏平均 mAP@0.5:0.95 选模型。
   - 长期类别不均衡用实例级重采样（RFS → IRFS → E-IRFS 指数加权），稀有类同时配合 Copy-Paste 或几何/色彩扰动增加多样性。
   - 稀有类不要只靠 `repeat` 复制同一张图：论文建议配合不同增强（色彩扰动、裁剪、贴图）避免过拟合。
2. **训练增广（OBB 约束）**
   - 可用：旋转（小角度）、平移、缩放、mosaic（适度）、HSV 小扰动、合成低光、crop/zoom、Copy-Paste。
   - 慎用/禁用：水平/垂直翻转（左右焊盘 2/3 类语义被翻转）、剪切/透视（框形状语义变化大）、mixup（叠加伪影）、cutmix。我们 v2 已全部关闭，正确。
   - 低光合成：γ/gain 衰减 + 噪声（2504.12169）；比例要控制，避免焊盘银白特征被系统性削弱（可做 15–25% 消融）。
3. **模型选择与损失**
   - 基线：YOLO11n-OBB / YOLOv8n(s)-OBB 预训练权重。工业缺陷论文多数在 YOLOv8/11 上加 P2 小目标头、SPD-Conv/ADown、BiFPN/GFPN、注意力（SimAM/EMA/CA/SGE/BiFormer）以及 WIoU/SIoU/PIoU 损失。
   - 细长目标：条带卷积（Strip R-CNN、OBB-RLSCD 方向空洞卷积）、解耦定位/角度分支；旋转损失 KLD/GWD/PIoU。
   - 但注意：改 backbone/head 会丢失预训练权重迁移、CPU 训练成本大增；600 张数据下改结构未必胜过"数据 + 调参"。
4. **训练策略**
   - 小 batch（8）+ AdamW + lr 8e-4~1e-3 + cos 退火 + warmup 3e + EMA + close_mosaic 10~30；从上一版 best.pt 初始化（相当于 continued training / fine-tune）。
   - 数据量少时常见两阶段：先全图/主类训练，再在含稀有类/裁片的平衡子集上低学习率微调（SimLTD、coarse-to-fine）。
   - 多模型集成、TTA、推理切片在本次比赛不可用（评测脚本固定）；蒸馏（如 WKD, arXiv:2412.08139）CPU 成本高，不建议临时做。

---

## 3. 与当前 v2 方案的对照

已覆盖（与论文做法一致）：
- 稀有类过采样（1/4 类 ×4、5 类 ×2）≈ E-IRFS 思路；
- 4 类 zoom crop（1000×1000，mult 1.0/1.45）≈ SAHI-SF/tiling；
- 低光副本（γ 1.12–1.45、gain 0.76–0.92，272 张）≈ 2504.12169 的衰减合成；
- 关闭 fliplr/flipud/shear/perspective/mixup/cutmix/copy_paste(仅分割) —— 保护 OBB 与左右焊盘语义；
- AdamW 8e-4 + cos + warmup 3 + wd 5e-4 + close_mosaic 30 + 从 v1 best 初始化。

可低成本补充（不改模型结构、可在开训前改数据脚本）：
1. 过采样权重改为实例感知的指数加权（E-IRFS）：1 类 4 框、4 类 22 框（train），图像级 4× 仍偏少；可把 4 类/1 类副本提高到 6–8×，但注意别把 0 类正常图淹没。
2. 低光副本比例/强度做小消融（比如 272→150–200 张，或降低到 γ≤1.3），避免 2/3 类焊盘银白被压暗。
3. 训练后段（close_mosaic 阶段）加入更干净的 crop 微调集，类似 coarse-to-fine 收尾。
4. 如要加 Copy-Paste：需实现带旋转的 OBB 贴图 + 标签重算（约 1–2h），风险是线体跨焊盘/背景不一致引入伪影，收益不确定；时间紧可不做。

不建议在本次剩余时间内做：
- 改 backbone/head（Strip R-CNN、P2 头、SPD-Conv、注意力等）：需重新迁移权重，CPU 时间不够，且影响导出合规性验证；
- 损失函数改造（KLD/GWD 等）：ultralytics 内置 OBB ProbIoU 已可用，改源码风险高；
- 蒸馏/集成/伪标签：评测端单 ONNX + 固定后处理，无法体现，且无未标注数据可用；
- 任何推理端预处理/增强/TTA：评测端固定预处理和 NMS，模型必须是标准 ultralytics 导出。

---

## 4. 主要检索关键词（复现用）

- `oriented bounding box industrial defect detection YOLO OBB 2024 2025`
- `YOLOv11-OBB weld seam slender rotating target PIoU`
- `PCB copper wire thin defect oriented bounding box`
- `Slicing Aided Hyper Inference SAHI small object detection`
- `Simple Copy-Paste data augmentation object detection`
- `Exponentially Weighted Instance-Aware Repeat Factor Sampling long-tailed YOLO`
- `synthetic low-light image pipeline object detection gamma noise`
- `KLD Gaussian Wasserstein rotated object detection loss`
- `Strip R-CNN large strip convolution oriented object detection`
