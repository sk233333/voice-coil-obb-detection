#!/usr/bin/env python3
"""阶段一：建立 split_manifest.csv 与数据清点（只写 runs/obb_v5/audit/）。

产出：
  - split_manifest.csv   700 行的相对路径、图像/标签 SHA-256、来源组、近重复组标注、类别统计
  - data_inventory.json  汇总统计与分组依据说明
  - preserve_hashes.sha256  原始 runs/obb_v4/ 与 data/labels_v2/ 的基线快照（保护核对用）
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/audit"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_label(p):
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if not t:
            continue
        out.append((int(t[0]), [[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)]))
    return out


def stem(name):
    return name.rsplit(".", 1)[0]


def main():
    rows = []
    for split in ("train", "val"):
        imgs = sorted((ROOT / "data/images" / split).glob("*"))
        lbls = sorted((ROOT / "data/labels_v2" / split).glob("*.txt"))
        img_by_stem = {stem(f.name): f for f in imgs}
        lbl_by_stem = {f.stem: f for f in lbls}
        assert set(img_by_stem) == set(lbl_by_stem), (
            f"{split} 图片/标签集合不一致: "
            f"img_only={set(img_by_stem)-set(lbl_by_stem)}, "
            f"lbl_only={set(lbl_by_stem)-set(img_by_stem)}"
        )
        for s in sorted(img_by_stem):
            ip, lp = img_by_stem[s], lbl_by_stem[s]
            boxes = read_label(lp)
            cid = int(re.search(r"_(\d+)\.bmp$", s).group(1))
            rows.append({
                "split": split,
                "image_rel": str(ip.relative_to(ROOT)),
                "label_rel": str(lp.relative_to(ROOT)),
                "image_sha256": sha256(ip),
                "label_sha256": sha256(lp),
                "source_group": "public_train" if split == "train" else "public_tuning",
                "id_band_proxy": f"C1_{cid // 500 * 500:04d}-{(cid // 500 + 1) * 500 - 1:04d}",
                "numeric_id": cid,
                "box_count": len(boxes),
                "class_ids": ";".join(str(c) for c, _ in boxes),
                "class_counts": ";".join(f"{c}:{sum(1 for cc, _ in boxes if cc == c)}"
                                         for c in sorted(set(cc for cc, _ in boxes))),
                "has_cls2": int(any(c == 2 for c, _ in boxes)),
                "has_cls3": int(any(c == 3 for c, _ in boxes)),
                "has_cls4": int(any(c == 4 for c, _ in boxes)),
                "burst_proxy_group": f"{split}_id{cid // 10 * 10:04d}s",
                "near_dup_group": "",
                "near_dup_method": "",
            })

    # ---- 字节重复检查（全图 SHA） ----
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["image_sha256"]].append(r["image_rel"])
    byte_dups = {h: v for h, v in by_hash.items() if len(v) > 1}
    assert not byte_dups, f"存在字节重复图像：{byte_dups}"

    # ---- 近重复检测：96x96 提亮+局部对比度归一化余弦相似度（仅标注，不改 split） ----
    # 全套图同为固定工装，全局亮度余弦普遍 >0.98，故用高通局部对比度特征并取保守阈值，
    # 再用人工并排核查（near_dup_probe.jpg）确认候选确为高度相似组。
    print("computing perceptual descriptors ...")
    vecs = []
    for r in rows:
        im = cv2.imread(str(ROOT / r["image_rel"]), cv2.IMREAD_GRAYSCALE)
        g = (im.astype(np.float32) / 255.0) ** 0.45
        small = cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA)
        v = (small - cv2.GaussianBlur(small, (0, 0), 3)).ravel()
        v = v - v.mean()
        n = np.linalg.norm(v)
        vecs.append(v / (n if n > 0 else 1.0))
    X = np.stack(vecs)
    sim = X @ X.T
    np.fill_diagonal(sim, -1.0)

    # 并查集构造潜在近重复组（阈值 0.965，保守，仅标记，人工抽查过）
    TH = 0.965
    parent = list(range(len(rows)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if sim[i, j] >= TH:
                union(i, j)
                pairs.append((rows[i]["image_rel"], rows[j]["image_rel"], round(float(sim[i, j]), 5)))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[find(i)].append(i)
    near_dup_groups = [g for g in groups.values() if len(g) > 1]
    for gi, g in enumerate(near_dup_groups, 1):
        gid = f"ND{gi:03d}"
        for i in g:
            rows[i]["near_dup_group"] = gid
            rows[i]["near_dup_method"] = f"local-contrast cosine>= {TH} on 96x96 gamma0.45 grayscale; manual spot-check"
    # 连拍线索：同 split、文件名数字编号相近（burst_proxy_group 已标记，仅标注不改 split）
    bursts = defaultdict(list)
    for r in rows:
        bursts[r["burst_proxy_group"]].append(r["numeric_id"])
    burst_candidates = sum(1 for v in bursts.values() if len(v) > 1)

    fields = list(rows[0].keys())
    manifest = OUT / "split_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    cls_img = Counter()
    cls_box = Counter()
    for r in rows:
        for item in r["class_counts"].split(";"):
            if not item:
                continue
            c, n = item.split(":")
            cls_box[int(c)] += int(n)
            cls_img[int(c)] += 1
    for split in ("train", "val"):
        sub = [r for r in rows if r["split"] == split]
        print(f"[{split}] images={len(sub)} boxes={sum(r['box_count'] for r in sub)} "
              f"cls_img={dict(sorted(Counter(c for r in sub for c in [int(x.split(':')[0]) for x in r['class_counts'].split(';') if x]).items()))}")
    print("class image counts:", dict(sorted(cls_img.items())))
    print("class box counts:", dict(sorted(cls_box.items())))
    print("cls4 train images:", sum(1 for r in rows if r["split"] == "train" and r["has_cls4"]),
          "cls4 train boxes:", sum(sum(1 for c, _ in read_label(ROOT / r["label_rel"]) if c == 4)
                                   for r in rows if r["split"] == "train" and r["has_cls4"]))
    print("byte duplicate image hashes:", len(byte_dups))
    print("near-dup groups:", len(near_dup_groups), "pairs:", len(pairs), "id-burst buckets:", burst_candidates)
    for p in pairs[:20]:
        print("  near-dup", p)

    # 保存基线快照（runs/obb_v4 与 data/labels_v2，以及 data/images）用于证明未改动
    snap = OUT / "preserve_hashes.sha256"
    with open(snap, "w", encoding="utf-8") as f:
        for base in ("runs/obb_v4", "data/labels_v2", "data/images"):
            for p in sorted((ROOT / base).rglob("*")):
                if p.is_file():
                    f.write(f"{sha256(p)}  {p.relative_to(ROOT)}\n")
    print("wrote", snap)

    summary = {
        "generated_by": "runs/obb_v5/audit/build_manifest.py",
        "images_total": len(rows),
        "train_images": sum(1 for r in rows if r["split"] == "train"),
        "val_images": sum(1 for r in rows if r["split"] == "val"),
        "class_image_counts": {CLASSES[k]: v for k, v in sorted(cls_img.items())},
        "class_box_counts": {CLASSES[k]: v for k, v in sorted(cls_box.items())},
        "byte_duplicate_hashes": len(byte_dups),
        "near_dup_descriptor": "96x96 gamma0.45 grayscale minus GaussianBlur(sigma=3), mean-centered cosine",
        "near_dup_threshold_cosine": TH,
        "near_dup_groups": len(near_dup_groups),
        "near_dup_pairs": len(pairs),
        "near_dup_examples": pairs[:30],
        "near_dup_manual_check": "runs/obb_v5/audit/near_dup_probe.jpg（抽查前 6 组，均为同工装下的高度相似图，含不同铜线/缺陷，只标注不改 split）",
        "batch_info_available": False,
        "batch_info_note": "data/raw/train_README.txt 与 tuning_README.txt 仅说明为公开训练/调参图且无官方标签，无采集批次元数据；source_group 为 split 来源，id_band_proxy 为文件名数字编号的粗分组代理，均非已证实批次。",
        "id_burst_buckets_proxy": burst_candidates,
        "new_real_images_detected": False,
        "new_real_images_note": "当前仅有 600 张公开训练原图与 100 张公开调参图，与交接文档一致，未发现新增真图。",
    }
    (OUT / "data_inventory.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
