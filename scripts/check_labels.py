"""检查自制 YOLO-OBB 标签是否符合官方标注规范。

    .venv/bin/python scripts/check_labels.py

规范：每行 class_id x1 y1 x2 y2 x3 y3 x4 y4，四点沿边界连续排列，
      归一化 0~1，边不得交叉且必须有有效面积；
      正常图有且仅有一个 Normal_Coil 框，缺陷图不得出现 Normal_Coil。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = [("train", ROOT / "data/labels/train"), ("val", ROOT / "data/labels/val")]


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_cross(p1, p2, q1, q2):
    d1, d2 = cross(p1, p2, q1), cross(p1, p2, q2)
    d3, d4 = cross(q1, q2, p1), cross(q1, q2, p2)
    return ((d1 > 0 > d2) or (d2 > 0 > d1)) and ((d3 > 0 > d4) or (d4 > 0 > d3))


def main():
    problems = []
    total = 0
    for split, folder in SETS:
        files = sorted(folder.glob("*.txt"))
        boxes = 0
        for f in files:
            lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
            ids = []
            for lineno, line in enumerate(lines, 1):
                parts = line.split()
                tag = f"{split}/{f.name}:{lineno}"
                if len(parts) != 9:
                    problems.append(f"{tag}: 应有 9 个字段，实际 {len(parts)}")
                    continue
                try:
                    cid = int(parts[0])
                    xy = [float(v) for v in parts[1:]]
                except ValueError:
                    problems.append(f"{tag}: 存在非数字字段")
                    continue
                if cid not in range(6):
                    problems.append(f"{tag}: class_id={cid} 越界(0~5)")
                if any(v < 0 or v > 1 for v in xy):
                    problems.append(f"{tag}: 坐标未归一化到 0~1")
                pts = [(xy[i], xy[i + 1]) for i in range(0, 8, 2)]
                if segments_cross(pts[0], pts[1], pts[2], pts[3]) or \
                   segments_cross(pts[1], pts[2], pts[3], pts[0]):
                    problems.append(f"{tag}: 旋转框四条边自交（四点顺序错误）")
                area = abs(sum(pts[i][0] * pts[(i + 1) % 4][1] -
                               pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))) / 2
                if area <= 1e-8:
                    problems.append(f"{tag}: 旋转框无有效面积")
                ids.append(cid)
                boxes += 1
            if 0 in ids and (len(ids) != 1 or any(c != 0 for c in ids)):
                problems.append(f"{split}/{f.name}: Normal_Coil 必须单独且仅有一个")
        total += len(files)
        print(f"[{split}] {len(files)} 个标签文件, {boxes} 个框")

    print("\n" + "=" * 58)
    if problems:
        print(f"[结论] 发现 {len(problems)} 个问题（最多显示 30 条）：")
        for p in problems[:30]:
            print("  -", p)
        raise SystemExit(1)
    print(f"[结论] {total} 个标签文件全部符合规范")


if __name__ == "__main__":
    main()
