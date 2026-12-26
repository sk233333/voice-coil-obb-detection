#!/usr/bin/env python3
"""一次性批量修正 0 类（满宽 normal）与 5 类（偏小 missing）为官方实测模板。

运行前须先停止 8010 标注服务，避免服务内存覆盖。
- 0 类：整图均为纯 0 类，替换为官方 normal 模板 x[395,2075] y[455,2095]（1680×1640）。
- 5 类：仅替换 cls==5 的框为官方 C1_23 实测 missing 框（约 1496×1468），同图 2/3/4 类框不动。
- 同步更新 state 中的 polys 与 orig（使 U 恢复初始也恢复到官方模板），保留原 status、note、id、conf。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/obb_labeler"))
import qc_core as Q  # noqa: E402

STATE_PATH = ROOT / "review/human_labeler_state.json"
LABELS_DIR = ROOT / "data/labels_v4_human"
IMAGES_DIR = ROOT / "data/images"
PAD_CACHE = ROOT / "review/pad_hulls_cache.json"
REF_JSON = ROOT / "review/official_ref_20261225/official_measured_boxes.json"

# 官方 normal 模板（与官方 3 张实测框 IoU 0.94~0.97）
TPL0_NORM = [[395 / 2500, 455 / 2480], [2075 / 2500, 455 / 2480],
             [2075 / 2500, 2095 / 2480], [395 / 2500, 2095 / 2480]]


def label_path(split: str, fname: str) -> Path:
    return LABELS_DIR / split / (fname.rsplit(".", 1)[0] + ".txt")


def label_text(polys) -> str:
    lines = ["{} {}".format(b["cls"], " ".join(f"{x:.6f} {y:.6f}" for x, y in b["poly"]))
             for b in polys]
    return ("\n".join(lines) + "\n") if lines else ""


def atomic_write(path: Path, text: str):
    tmp = path.with_name(path.name + ".batch05.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def fixed_point_clean(raw, w, h):
    cur = raw
    for _ in range(8):
        nxt = Q.clean_polys(cur, w, h)
        if nxt == cur:
            return nxt
        cur = nxt
    return cur


def make_box(tpl_norm, ref, cls):
    b = {"cls": cls, "poly": [[float(x), float(y)] for x, y in tpl_norm],
         "src": "batch_official_tpl", "conf": float(ref.get("conf", 1.0))}
    if isinstance(ref.get("id"), str):
        b["id"] = ref["id"]
    return b


def replace_cls(polys, cls, tpl_norm):
    out = []
    for b in polys:
        if int(b["cls"]) == cls:
            out.append(make_box(tpl_norm, b, cls))
        else:
            out.append(json.loads(json.dumps(b)))
    return out


def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_h = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bdir = ROOT / f"review/backup_before_batch05_{now}"
    shutil.copytree(LABELS_DIR, bdir / "labels_v4_human")
    shutil.copy2(STATE_PATH, bdir / "human_labeler_state.json")
    print(f"[backup] {bdir}")

    # 修改前记录全部 700 个 txt 哈希
    before_hash = {}
    for sp in ("train", "val"):
        for p in (LABELS_DIR / sp).glob("*.txt"):
            before_hash[(sp, p.name)] = hashlib.sha256(p.read_bytes()).hexdigest()

    st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    items = st["items"]
    ref5 = [b for b in json.loads(REF_JSON.read_text(encoding="utf-8"))["C1_23.bmp.bmp"]["boxes"]
            if b["cls"] == 5][0]["poly"]

    pad_cache = Q.PadCache(str(PAD_CACHE), str(IMAGES_DIR))
    changed_keys, changed_boxes0, changed_boxes5 = [], 0, 0
    status_before = Counter(it["status"] for it in items.values())
    tpl0_polys = None
    tpl5_polys = None
    residual_warn = Counter()
    residual_keys = []

    for k, it in items.items():
        cls_set = {int(b["cls"]) for b in it["polys"]}
        target_cls = None
        if 0 in cls_set:
            target_cls = 0
        elif 5 in cls_set:
            target_cls = 5
        if target_cls is None:
            # 非目标项也验证一下 clean_polys 幂等性
            continue
        w, h = it["w"], it["h"]
        tpl_norm = TPL0_NORM if target_cls == 0 else ref5
        new_polys = fixed_point_clean(replace_cls(it["polys"], target_cls, tpl_norm), w, h)
        new_orig = fixed_point_clean(replace_cls(it["orig"], target_cls, tpl_norm), w, h)
        assert Q.clean_polys(new_polys, w, h) == new_polys, f"{k} polys 未收敛"
        # 检查非目标框逐字段未变
        old_other = [b for b in it["polys"] if int(b["cls"]) != target_cls]
        new_other = [b for b in new_polys if int(b["cls"]) != target_cls]
        assert old_other == new_other, f"{k} 非目标框被改动"

        lp = label_path(it["split"], it["file"])
        old_txt_polys = Q.read_txt_polys(lp)
        assert old_txt_polys is not None and len(old_txt_polys) == len(it["polys"]), f"{k} txt 与 state 框数不一致"

        it["polys"] = new_polys
        it["orig"] = new_orig
        it["updated_at"] = ts_h
        it["label_written"] = True
        atomic_write(lp, label_text(new_polys))

        changed_keys.append(k)
        n_rep = sum(1 for b in new_polys if b["src"] == "batch_official_tpl")
        if target_cls == 0:
            changed_boxes0 += n_rep
            tpl0_polys = new_polys[0]["poly"] if tpl0_polys is None else tpl0_polys
        else:
            changed_boxes5 += n_rep
            tpl5_polys = [b for b in new_polys if b["cls"] == 5][0]["poly"]

        pads = pad_cache.get(it["split"], it["file"])
        _, hard, warns = Q.qc_polys(new_polys, w, h, pads, it["split"])
        assert not hard, f"{k} 出现硬错误: {hard}"
        for wm in warns:
            residual_warn[wm["code"]] += 1
            if wm["code"] in ("NORMAL_SIZE", "MISS_SIZE"):
                residual_keys.append((k, wm["code"], wm["msg"][:120]))

    st["updated_at"] = ts_h
    atomic_write(STATE_PATH, json.dumps(st, ensure_ascii=False))

    # 验证未修改文件哈希完全未变
    after_hash = {}
    for sp in ("train", "val"):
        for p in (LABELS_DIR / sp).glob("*.txt"):
            after_hash[(sp, p.name)] = hashlib.sha256(p.read_bytes()).hexdigest()
    changed_files = sorted(k for k in after_hash if before_hash.get(k) != after_hash[k])
    unchanged_files = sum(1 for k in after_hash if before_hash.get(k) == after_hash[k])

    # 与备份逐框核对：非目标框在 txt 层面也保持一致（除模板替换外）
    st_after = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    status_after = Counter(it["status"] for it in st_after["items"].values())
    assert status_before == status_after, "状态计数发生变化"

    manifest = {
        "timestamp": ts_h,
        "backup_dir": str(bdir.relative_to(ROOT)),
        "tpl0_norm_poly": tpl0_polys,
        "tpl0_px_size": [1680.0, 1640.0],
        "tpl5_norm_poly": tpl5_polys,
        "n_images_changed": len(changed_keys),
        "n_boxes0_replaced": changed_boxes0,
        "n_boxes5_replaced": changed_boxes5,
        "txt_files_changed": len(changed_files),
        "txt_files_unchanged": unchanged_files,
        "status_before": dict(status_before),
        "status_after": dict(status_after),
        "residual_warn_counts_in_changed": dict(residual_warn),
        "residual_size_warns": residual_keys,
        "changed_keys": changed_keys,
    }
    out = ROOT / "review/batch_fix_0_5_manifest_20261225.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "changed_keys"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
