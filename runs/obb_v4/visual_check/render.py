"""Render a fixed, ranking-independent sample on the unmodified public tuning split."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V4 = HERE.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(V4 / "native/config/yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(V4 / "native/config/mpl"))
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from ultralytics.utils import torch_utils

torch_utils.NUM_THREADS = 4
cv2.setNumThreads(1)
NAMES = ["正常线圈", "线圈位移", "左焊盘杂散铜", "右焊盘杂散铜", "线圈杂散铜", "线圈缺失"]
COLORS = ["#EAEAEA", "#DD83E7", "#F5B547", "#55C8FE", "#8FEB80", "#FF8291"]
MODELS = [
    ("v2 基线", ROOT / "runs/obb_v2_no_dark/weights/best.pt"),
    ("难例微调 · seed 83", V4 / "native/train/weights/last.pt"),
    ("权重插值 · seed 83", V4 / "interpolation/candidate.pt"),
]
DISPLAY_CONFIDENCE, GAMMA = 0.05, 0.48
TILE = 384
HEIGHT = round(TILE * 2480 / 2500)
GUTTER, MARGIN = 14, 26
BAND = 41


def font(size, bold=False):
    family = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{family}.ttc", size, index=2)


def fixed_sample():
    labels = sorted((ROOT / "data/labels_v2/val").glob("*.txt"))
    rows = []
    for cls in (2, 3, 4):
        files = [p for p in labels if any(int(r.split()[0]) == cls for r in p.read_text().splitlines())]
        for proportion in (1 / 3, 2 / 3):
            i = round(proportion * (len(files) - 1))
            rows.append((cls, files[i], i + 1, len(files)))
    assert len({p for _, p, _, _ in rows}) == 6
    return rows


def gt_boxes(file):
    boxes = []
    for line in file.read_text().splitlines():
        label, *poly = line.split()
        boxes.append((int(label), np.array(poly, np.float32).reshape(4, 2), None))
    return boxes


def predictions(model, source):
    result = model.predict(str(source), imgsz=640, batch=1, device="cpu", half=False,
                           rect=False, conf=0.001, iou=0.7, max_det=300, augment=False,
                           verbose=False, save=False)[0]
    obb = result.obb
    return [(int(c), p.numpy(), float(s))
            for c, p, s in zip(obb.cls.cpu(), obb.xyxyxyxyn.cpu(), obb.conf.cpu())
            if s >= DISPLAY_CONFIDENCE]


def rendered_tile(source_rgb, boxes):
    im = source_rgb.copy()
    d = ImageDraw.Draw(im)
    labels = []
    for cls, points, score in boxes:
        coords = [tuple(map(int, xy)) for xy in np.rint(points * [TILE - 1, HEIGHT - 1])]
        d.line(coords + [coords[0]], fill="black", width=4, joint="curve")
        d.line(coords + [coords[0]], fill=COLORS[cls], width=2, joint="curve")
        tag = str(cls) if score is None else f"{cls}  {score:.2f}"
        x, y = min(coords, key=lambda xy: xy[1])
        labels.append((cls, tag, x, y))
    used = []
    for cls, tag, x, y in labels:
        tw = d.textlength(tag, font=SMALL) + 10
        x = int(np.clip(x, 1, TILE - tw - 1))
        y = int(np.clip(y - 22, 1, HEIGHT - 23))
        def overlaps(y0):
            return any(x < x1 and x+tw > x0 and y0 < y1 and y0+21 > ya for x0, ya, x1, y1 in used)
        for trial in sorted(range(1, HEIGHT - 21), key=lambda trial: abs(trial - y)):
            if not overlaps(trial):
                y = trial
                break
        used.append((x, y, x + tw, y + 21))
        d.rounded_rectangle((x,y,x+tw,y+21), radius=3, fill="#15191D", outline=COLORS[cls])
        d.text((x+5,y+10), tag, fill=COLORS[cls], font=SMALL, anchor="lm")
    if not boxes:
        d.rounded_rectangle((6,7,112,31), radius=3, fill="#171A1E")
        d.text((12,18), "阈值内无框", fill="white", font=SMALL, anchor="lm")
    return im


SMALL = font(14, bold=True)
def main():
    cols = [title for title,_ in MODELS]
    models = [YOLO(str(p)) for _,p in MODELS]
    rows = fixed_sample()
    W = MARGIN * 2 + 4 * TILE + 3 * GUTTER
    top = 169
    H = top + len(rows) * (BAND + HEIGHT + 7) + MARGIN
    board = Image.new("RGB", (W,H), "#F6F7F5")
    draw = ImageDraw.Draw(board)
    draw.text((MARGIN,12), "焊盘与线圈杂散铜  |  旋转框预测核对", font=font(30,True), fill="#122531")
    draw.text((MARGIN,63), "同一张原始 BMP 输入三个模型，固定 640 × 640、batch 1。图像仅在展示时提亮（γ = 0.48）。", font=font(17), fill="#304757")
    draw.text((MARGIN,94), "显示所有类别中置信度 ≥ 0.05 的预测，标签为类别编号与置信度。推理 conf = 0.001，NMS IoU = 0.7。", font=font(16), fill="#304757")
    for col,title in enumerate(["人工复核标注",*cols]):
        x = MARGIN + col * (TILE + GUTTER)
        draw.rectangle((x,131,x+TILE-1,165), fill="#213947")
        draw.text((x+10,148), title, font=font(18,True), fill="white", anchor="lm")
    lut = np.round(255 * (np.arange(256)/255)**GAMMA).astype(np.uint8)
    for i, (cls,label,pos,total) in enumerate(rows):
        y = top + i * (BAND + HEIGHT + 7)
        source = ROOT / "data/images/val" / (label.stem + ".bmp")
        draw.text((MARGIN,y+18), f"{source.name}     ·     {cls} 类 {NAMES[cls]}     ·     同类验证图按文件名排序第 {pos} / {total} 张",
                  font=font(17,True), fill="#183444", anchor="lm")
        raw = cv2.imread(str(source))
        display = cv2.cvtColor(cv2.resize(cv2.LUT(raw, lut), (TILE,HEIGHT), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(display)
        for col, boxes in enumerate([gt_boxes(label), *[predictions(model,source) for model in models]]):
            board.paste(rendered_tile(tile,boxes), (MARGIN+col*(TILE+GUTTER),y+BAND))
    board.save(HERE/"predictions.jpg", quality=90, optimize=True, subsampling=0)
    print(HERE/"predictions.jpg",board.size)


if __name__ == "__main__":
    main()
