#!/usr/bin/env python3
"""标注/训练前标签预检（防历史错误复发）。

用法：
  .venv/bin/python scripts/precheck_labels.py \
      --labels-dir data/labels_v3 --report-md review/precheck_labels_v3.md
退出码：0 = 硬项预检通过；1 = 存在必须修复的硬项问题（文件缺失/格式/自交非矩形/0 与缺陷混框/1+5 共存/train-val 双峰错位）。
注：2026-12-25 按官方培训视频实测更正：2/3 类不要求包全整片焊盘（官方实测焊盘覆盖率 19%~92%，短边约 22~46px@640），
原“2/3 焊盘覆盖率 <99.5% 阻断”已废弃；尺寸与框重叠检查全部作为非阻断软提醒列出。
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "obb_labeler"))
import qc_core as Q  # noqa: E402


def list_images(images_dir):
    out = []
    for sp in ("train", "val"):
        d = Path(images_dir) / sp
        for f in sorted(d.iterdir()):
            if f.is_file() and not f.name.startswith("."):
                out.append((sp, f.name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", default="data/labels_v3")
    ap.add_argument("--images-dir", default="data/images")
    ap.add_argument("--pad-cache", default="review/pad_hulls_cache.json")
    ap.add_argument("--report-md", default="")
    ap.add_argument("--report-json", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    labels_dir = ROOT / args.labels_dir
    images_dir = ROOT / args.images_dir
    imgs = list_images(images_dir)
    pad_cache = Q.PadCache(ROOT / args.pad_cache, images_dir)

    missing_pad = [(sp, fn) for sp, fn in imgs if f"{sp}/{fn}" not in pad_cache.data]
    if missing_pad:
        print(f"[pad] 计算 {len(missing_pad)} 张图的焊盘凸包（多线程）...", flush=True)
        def _one(pair):
            sp, fn = pair
            pad_cache.get(sp, fn)
            return True
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(_one, missing_pad))
        pad_cache.save()
        print("[pad] 焊盘凸包已缓存", flush=True)

    expected_txt = {(sp, fn.rsplit(".", 1)[0] + ".txt") for sp, fn in imgs}
    actual_txt = set()
    for sp in ("train", "val"):
        d = labels_dir / sp
        if d.exists():
            for f in d.glob("*.txt"):
                actual_txt.add((sp, f.name))
    missing_txt = sorted(expected_txt - actual_txt)
    extra_txt = sorted(actual_txt - expected_txt)

    fmt_errors = []
    hard_items = []
    pad_miss_items = []
    per_cls_short = defaultdict(list)   # (split, cls) -> [short640]
    wide_cnt = Counter()
    cls_cnt = {"train": Counter(), "val": Counter()}
    warn_cnt = Counter()
    warn_samples = defaultdict(list)
    non_rect_items = []

    # 先按原始中位数计算全局中位（以中位数为参考）
    for sp, fn in imgs:
        p = labels_dir / sp / (fn.rsplit(".", 1)[0] + ".txt")
        if not p.exists():
            continue
        try:
            polys = Q.read_txt_polys(p)
        except Exception as e:
            fmt_errors.append(f"{sp}/{p.name}: {e}")
            continue
        for b in polys:
            pts = np.array([[x * 2500, y * 2480] for x, y in b["poly"]], np.float32)
            _, _, spx, _ = Q.rect_dims_px(pts)
            c = int(b["cls"])
            cls_cnt[sp][c] += 1
            if c in (2, 3):
                s640 = spx * 640.0 / 2500.0
                per_cls_short[(sp, c)].append(s640)
                if s640 > Q.WIDE_SHORT_640:
                    wide_cnt[(sp, c)] += 1

    medians = {f"{sp}_{c}": (float(np.median(v)) if v else 0.0)
               for (sp, c), v in per_cls_short.items()}

    for sp, fn in imgs:
        p = labels_dir / sp / (fn.rsplit(".", 1)[0] + ".txt")
        if not p.exists():
            continue
        try:
            polys = Q.read_txt_polys(p)
        except Exception:
            continue  # 已计入 fmt_errors
        # 原始读入未做 clean，再独立做几何硬检查
        for i, b in enumerate(polys):
            vals = [x for pt in b["poly"] for x in pt]
            if not all(0.0 <= x <= 1.0 for x in vals):
                fmt_errors.append(f"{sp}/{p.name} 第{i+1}框坐标越界 [0,1]")
            px = [[x * 2500, y * 2480] for x, y in b["poly"]]
            if Q.self_intersect(px) or not Q.is_convex_quad(px):
                fmt_errors.append(f"{sp}/{p.name} 第{i+1}框自交或非凸")
        _, hard, warns = Q.qc_polys(polys, 2500, 2480, pad_cache.get(sp, fn), sp, medians)
        if hard:
            hard_items.append({"file": f"{sp}/{fn}", "errors": hard})
        for w in warns:
            warn_cnt[w["code"]] += 1
            if w["code"] == "PAD_FAR":
                pad_miss_items.append(f"{sp}/{fn} {w['msg']}")
            if w["code"] == "NON_RECT":
                non_rect_items.append(f"{sp}/{fn} {w['msg']}")
            if len(warn_samples[w["code"]]) < 8:
                warn_samples[w["code"]].append(f"{sp}/{fn}: {w['msg']}")

    bimodal = {}
    bimodal_ok = True
    for c in (2, 3):
        mt, mv = medians.get(f"train_{c}", 0), medians.get(f"val_{c}", 0)
        diff = abs(mt - mv)
        ok = diff <= Q.BIMODAL_DIFF_MAX
        bimodal_ok = bimodal_ok and ok
        bimodal[c] = {"train_med": round(mt, 1), "val_med": round(mv, 1), "diff": round(diff, 1), "ok": ok}

    checks = {
        "标签文件齐全（700 张图各有对应 txt，无多余 txt）": len(missing_txt) == 0 and len(extra_txt) == 0,
        "格式与几何合法（9 字段、坐标 [0,1]、无自交、凸四边形）": len(fmt_errors) == 0,
        "无 1+5 共存 / 0 类混框硬冲突": len(hard_items) == 0,
        "train/val 2/3 类短边无双峰错位（中位差 ≤12px@640）": bimodal_ok,
        "所有四点均为标准旋转矩形（与训练 minAreaRect 完全一致）": len(non_rect_items) == 0,
    }
    passed = all(checks.values())

    # 宽框尾部占比差（防“中位数对齐但 val 宽框尾部比例远高于 train”的隐性错位）
    wide_ratio = {}
    for c in (2, 3):
        n_t = len(per_cls_short[("train", c)])
        n_v = len(per_cls_short[("val", c)])
        rt = 100.0 * wide_cnt[("train", c)] / max(n_t, 1)
        rv = 100.0 * wide_cnt[("val", c)] / max(n_v, 1)
        wide_ratio[str(c)] = {"train_pct": round(rt, 1), "val_pct": round(rv, 1),
                              "diff_pp": round(abs(rv - rt), 1), "warn": abs(rv - rt) > 15.0}

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "labels_dir": str(labels_dir.relative_to(ROOT)) if str(labels_dir).startswith(str(ROOT)) else str(labels_dir),
        "passed": passed,
        "checks": checks,
        "train_images": sum(1 for sp, _ in imgs if sp == "train"),
        "val_images": sum(1 for sp, _ in imgs if sp == "val"),
        "missing_txt": [f"{s}/{n}" for s, n in missing_txt[:20]],
        "extra_txt": [f"{s}/{n}" for s, n in extra_txt[:20]],
        "fmt_errors": fmt_errors[:20],
        "hard_items": hard_items[:20],
        "pad_miss_count": len(pad_miss_items),
        "pad_miss_samples": pad_miss_items[:10],
        "bimodal": bimodal,
        "box_counts": {sp: {Q.CLASSES[c]: cls_cnt[sp][c] for c in range(6)} for sp in ("train", "val")},
        "wide_short_threshold_640": Q.WIDE_SHORT_640,
        "wide_box_over_threshold": {f"{sp}_{c}": f"{wide_cnt[(sp, c)]}/{len(per_cls_short[(sp, c)])}"
                                    for sp in ("train", "val") for c in (2, 3)},
        "wide_ratio_over_threshold": wide_ratio,
        "wide_box_110": {f"{sp}_{c}": f"{wide_cnt[(sp, c)]}/{len(per_cls_short[(sp, c)])}"
                         for sp in ("train", "val") for c in (2, 3)},
        "wide_ratio_110": wide_ratio,
        "non_rect_count": len(non_rect_items),
        "non_rect_samples": non_rect_items[:20],
        "short640_medians": {f"{sp}_{c}": round(medians.get(f"{sp}_{c}", 0), 1)
                             for sp in ("train", "val") for c in (2, 3)},
        "soft_warning_counts": dict(warn_cnt),
        "soft_warning_samples": {k: v for k, v in warn_samples.items()},
    }

    if args.report_json:
        (ROOT / args.report_json).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.report_md:
        L = [f"# 标签预检报告：{summary['labels_dir']}", "",
             f"- 生成时间：{summary['time']}",
             f"- 总结论：**{'PASS（硬项通过；尺寸/重叠软提醒见下，训练前建议核对）' if passed else 'FAIL（存在硬项问题）'}**", "",
             "## 硬项检查", "", "| 检查项 | 结果 |", "|---|---|"]
        for k, v in checks.items():
            L.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
        L += ["", "## 官方培训视频实测参考尺寸（2026-12-25 核对原视频）", "",
              "- `0` 类 normal：约 1620~1730 × 1607~1683 px，左右焊盘覆盖率 100%，不顶满全图宽（与旧 2500×2180 满宽框 IoU 仅 0.49~0.51）。",
              "- `1` 类位移：框偏移后的线圈本体，官方实测约 1232×1234 px（细铜线另按 2/3/4 标）。",
              "- `2/3` 类焊盘：以焊盘为基点 + 向外伸出铜线，**不要求包全整片焊盘**；官方实测焊盘覆盖率 19%~92%，短边约 22~46px@640（整图约 88~180px），长约 520~954px。穿过主线圈的长铜线应另用 4 类窄框贴线。",
              "- `4` 类主线圈杂铜：只贴线窄框（短边约 23~51px@640，整图约 90~200px），尽量不进入焊盘区域；一根连续线一个框。",
              "- `5` 类 missing：覆盖整个线圈所在环的大框，官方实测约 1496×1468 px（不是整图，也不宜只有 1170×1130）；视频 14:25 粉色 `straycopper` 标签框已于 14:30 被讲师更正为 `missing`，属 5 类而非 4 类。",
              "- 任意两框尽量不交叉/重叠（官方 2+4+3 组合实测两两重叠均为 0）。", "",
              "## 2/3 类框宽（短边，折算 640 输入尺度）train/val 一致性核对", "",
              f"| 类别 | train 中位数 | val 中位数 | 差值 | 宽框(>{Q.WIDE_SHORT_640:.0f}px@640) train/val | 宽框占比 train vs val | 判定 |", "|---|---|---|---|---|---|---|"]
        for c in (2, 3):
            b = bimodal[c]
            wr = wide_ratio[str(c)]
            L.append(f"| {c} 类 | {b['train_med']} px | {b['val_med']} px | {b['diff']} px | "
                     f"{summary['wide_box_over_threshold'][f'train_{c}']} / {summary['wide_box_over_threshold'][f'val_{c}']} | "
                     f"{wr['train_pct']}% vs {wr['val_pct']}%（差 {wr['diff_pp']}pp{'，偏大需复核' if wr['warn'] else ''}） | {'OK' if b['ok'] else '错位'} |")
        L += ["", "## 各类框数", "",
              f"- train：{summary['box_counts']['train']}",
              f"- val：{summary['box_counts']['val']}", "",
              "## 非阻断性提示（仅提醒人工复核，不影响 PASS 判定）", "",
              f"- 软提示统计：{summary['soft_warning_counts'] or '无'}",
              f"- 2/3 与对应焊盘几乎不接触的框数（PAD_FAR，软提醒）：{len(pad_miss_items)}",
              ""]
        if pad_miss_items:
            L += ["### 与焊盘接触不足样例", ""] + [f"- {s}" for s in summary["pad_miss_samples"]] + [""]
        for k, ss in summary["soft_warning_samples"].items():
            L.append(f"### {k} 示例")
            L.extend(f"- {s}" for s in ss)
            L.append("")
        if fmt_errors or hard_items:
            L += ["## 阻断错误明细", ""]
            L += [f"- {s}" for s in fmt_errors] + [f"- {s['file']}: {s['errors']}" for s in hard_items]
        (ROOT / args.report_md).write_text("\n".join(L), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("passed", "checks", "bimodal", "wide_box_over_threshold",
                                              "pad_miss_count", "soft_warning_counts")}, ensure_ascii=False, indent=1))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
