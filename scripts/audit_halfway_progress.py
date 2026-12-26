#!/usr/bin/env python
"""只读审计当前人工标注进度（默认 labels_v4_human + human_labeler_state.json）。

检查：
1. state / API / 磁盘 txt 三方一致性、已复核/未复核统计、相对 labels_v3 的改动清单。
2. 每个框相对 orig 的中心位移(px@640)、长短边变化、角度变化、IoU；铜线像素保留率与局部漏线情况。
3. 焊盘覆盖、宽框/窄框、4类含焊盘、拆线/重复框、1类铜绕组覆盖率、5类框位置一致性、train/val 分布。
输出 JSON 汇总供渲染目检脚本使用，绝不修改标签。
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "obb_labeler"))
import qc_core as Q  # noqa: E402


def iou_poly(p1, p2, w, h):
    a = np.array([[x * w, y * h] for x, y in p1], np.float32)
    b = np.array([[x * w, y * h] for x, y in p2], np.float32)
    ha, hb = Q.hull_of(a), Q.hull_of(b)
    inter = Q.inter_area(ha, hb)
    union = Q.poly_area_px(ha) + Q.poly_area_px(hb) - inter
    return inter / max(union, 1.0)


def match_boxes(old, new, w, h):
    """同类别贪心 IoU 匹配，返回 (pairs[(oi, ni, iou)], unmatched_old, unmatched_new)。"""
    cand = []
    for oi, ob in enumerate(old):
        for ni, nb in enumerate(new):
            if int(ob["cls"]) == int(nb["cls"]):
                cand.append((iou_poly(ob["poly"], nb["poly"], w, h), oi, ni))
    cand.sort(reverse=True)
    uo, un, pairs = set(), set(), []
    for v, oi, ni in cand:
        if oi in uo or ni in un:
            continue
        uo.add(oi)
        un.add(ni)
        pairs.append((oi, ni, v))
    pairs.sort()
    uo_list = [i for i in range(len(old)) if i not in uo]
    un_list = [i for i in range(len(new)) if i not in un]
    return pairs, uo_list, un_list


def main():
    st = json.loads((ROOT / "review/human_labeler_state.json").read_text())
    pad_cache = Q.PadCache(ROOT / "review/pad_hulls_cache.json", ROOT / "data/images")
    # 用 API brief 拿服务端的最新 QC 计数作交叉核对（只读）
    try:
        api_sum = json.loads(urllib.request.urlopen("http://127.0.0.1:8010/api/state", timeout=15).read())
        api_briefs = api_sum["items"]
    except Exception as e:
        api_sum, api_briefs = None, {}

    scale_const = 640.0 / 2500.0
    summary = {
        "n_total": len(st["items"]),
        "status_counts": dict(Counter(it["status"] for it in st["items"].values())),
        "label_written_false": [],
        "state_vs_disk_mismatch": [],
        "api_status_diff": [],
        "accepted_with_geom_change": [],
        "unreviewed_with_geom_change": [],
        "all_changed_images": [],
        "warn_counts_all": {},
        "warn_items": [],
        "hard_items": [],
        "cls1_report": [],
        "cls5_stats": {},
        "bimodal": {},
        "accepted_vs_unreviewed_bimodal": {},
    }
    warn_counter = Counter()
    short_sc = defaultdict(list)
    short_sc_acc = defaultdict(list)
    short_sc_un = defaultdict(list)
    cls5_rows = []

    # 预先读取所有磁盘标签行，避免重复读
    for key in sorted(st["items"].keys()):
        it = st["items"][key]
        sp, fn = key.split("::")
        w, h = it["w"], it["h"]
        sc = 640.0 / max(w, h)
        txtp = ROOT / "data/labels_v4_human" / sp / (fn.rsplit(".", 1)[0] + ".txt")
        disk = Q.read_txt_polys(txtp) if txtp.exists() else []
        if not it.get("label_written", True):
            summary["label_written_false"].append(key)
        # 磁盘 vs state（按集合 IoU>=0.999 匹配）
        ps, uo, un = match_boxes(it["polys"], disk or [], w, h)
        if uo or un or len(ps) != len(it["polys"]) or any(v < 0.999 for _, _, v in ps):
            summary["state_vs_disk_mismatch"].append(key)
        if key in api_briefs and api_briefs[key].get("status") != it["status"]:
            summary["api_status_diff"].append((key, it["status"], api_briefs[key].get("status")))

        polys = it["polys"]
        orig = it["orig"]
        pads = pad_cache.get(sp, fn)
        metrics, hard, warns = Q.qc_polys(polys, w, h, pads, sp, None)
        for wd in warns:
            warn_counter[wd["code"]] += 1
        if warns:
            summary["warn_items"].append({
                "key": key, "status": it["status"], "classes": [int(b["cls"]) for b in polys],
                "codes": [x["code"] for x in warns],
                "msgs": [x["msg"] for x in warns],
                "updated_at": it.get("updated_at"),
            })
        if hard:
            summary["hard_items"].append((key, hard))

        # 几何改动 vs orig
        pairs, uo, un = match_boxes(orig, polys, w, h)
        box_changes = []
        max_shift640 = 0.0
        for oi, ni, iou in pairs:
            ob, nb = orig[oi], polys[ni]
            opx = np.array([[x * w, y * h] for x, y in ob["poly"]], np.float32)
            npx = np.array([[x * w, y * h] for x, y in nb["poly"]], np.float32)
            (ocx, ocy), oL, oS, oa = Q.rect_dims_px(opx)
            (ncx, ncy), nL, nS, na = Q.rect_dims_px(npx)
            shift_px = math.hypot(ncx - ocx, ncy - ocy)
            shift640 = shift_px * sc
            da = abs((na - oa + 90) % 180 - 90)
            # 非 pad 铜色像素在原框中的保留率（衡量是否把铜线甩出框外）
            box_changes.append({
                "oi": oi, "ni": ni, "cls": int(nb["cls"]),
                "iou": round(iou, 4), "shift_px": round(shift_px, 1), "shift640": round(shift640, 1),
                "center_xy_norm": [round(ncx / w, 4), round(ncy / h, 4)],
                "L_old640": round(oL * sc, 1), "L_new640": round(nL * sc, 1),
                "S_old640": round(oS * sc, 1), "S_new640": round(nS * sc, 1),
                "dL_pct": round((nL / max(oL, 1) - 1) * 100, 1),
                "dS_pct": round((nS / max(oS, 1) - 1) * 100, 1),
                "dAngle": round(da, 2), "src": nb.get("src", "txt"),
                "pad_cover_cur": round(metrics[ni]["padL_cover"] if nb["cls"] == 2 else (metrics[ni]["padR_cover"] if nb["cls"] == 3 else 0), 4),
                "pad_cover_orig": None,
            })
            max_shift640 = max(max_shift640, shift640)
        # 计算 orig 对应框的 pad 覆盖率作为对比
        o_metrics, _, _ = Q.qc_polys(orig, w, h, pads, sp, None)
        for bc in box_changes:
            if bc["cls"] == 2:
                bc["pad_cover_orig"] = o_metrics[bc["oi"]]["padL_cover"]
            elif bc["cls"] == 3:
                bc["pad_cover_orig"] = o_metrics[bc["oi"]]["padR_cover"]

        has_change = bool(uo or un or any(c["iou"] < 0.995 or abs(c["dS_pct"]) > 1.0 or abs(c["dL_pct"]) > 1.0 or c["dAngle"] > 0.5 for c in box_changes))
        rec = {
            "key": key, "split": sp, "status": it["status"], "updated_at": it.get("updated_at"),
            "n_orig": len(orig), "n_new": len(polys),
            "cls_orig": [int(b["cls"]) for b in orig], "cls_new": [int(b["cls"]) for b in polys],
            "added_boxes": [{"ni": i, "cls": int(polys[i]["cls"]), "S640": metrics[i]["short640"], "L640": round(metrics[i]["long_px"] * sc, 1)} for i in un],
            "removed_boxes": [{"oi": i, "cls": int(orig[i]["cls"])} for i in uo],
            "box_changes": box_changes, "max_shift640": round(max_shift640, 1),
            "warn_codes": sorted(set(x["code"] for x in warns)),
            "warnings": [x["msg"] for x in warns],
        }
        if has_change:
            summary["all_changed_images"].append(rec)
            if it["status"] == "accepted":
                summary["accepted_with_geom_change"].append(rec)
            else:
                summary["unreviewed_with_geom_change"].append(rec)

        # 2/3 短边统计
        for i, b in enumerate(polys):
            c = int(b["cls"])
            if c in (2, 3):
                s640 = metrics[i]["short640"]
                short_sc[(sp, c)].append(s640)
                if it["status"] == "accepted":
                    short_sc_acc[(sp, c)].append(s640)
                else:
                    short_sc_un[(sp, c)].append(s640)
            elif c == 5:
                px = np.array([[x * w, y * h] for x, y in b["poly"]], np.float32)
                (cx, cy), L, S, ang = Q.rect_dims_px(px)
                cls5_rows.append((key, it["status"], round(cx / w, 4), round(cy / h, 4), round(L * sc, 1), round(S * sc, 1), it.get("updated_at")))

    summary["warn_counts_all"] = dict(warn_counter)

    # 1 类铜绕组覆盖检查（16 张全查）
    pad_data = pad_cache.data
    for key in sorted(st["items"].keys()):
        it = st["items"][key]
        if not any(int(b["cls"]) == 1 for b in it["polys"]):
            continue
        sp, fn = key.split("::")
        w, h = it["w"], it["h"]
        im = cv2.imread(str(ROOT / "data/images" / sp / fn))
        _, _, strong, _ = Q.build_maps(im)
        pmask = np.zeros((h, w), np.uint8)
        for s in ("L", "R"):
            cv2.fillPoly(pmask, [np.array(pads := pad_data[f"{sp}/{fn}"][s], np.int32)], 1)
        copper = strong & (pmask == 0)
        tot = int(copper.sum())
        best = {"cover": 0.0, "weak_cover": 0.0}
        _, weak, _, _ = Q.build_maps(im)
        wcopper = weak & (pmask == 0)
        wtot = int(wcopper.sum())
        for b in it["polys"]:
            if int(b["cls"]) != 1:
                continue
            bmask = np.zeros((h, w), np.uint8)
            pts = np.array([[x * w, y * h] for x, y in b["poly"]], np.int32)
            cv2.fillPoly(bmask, [pts], 1)
            cov = float((copper & (bmask > 0)).sum()) / max(tot, 1)
            wcov = float((wcopper & (bmask > 0)).sum()) / max(wtot, 1)
            if cov > best["cover"]:
                best = {"cover": cov, "weak_cover": wcov}
        summary["cls1_report"].append({
            "key": key, "status": it["status"], "cover": round(best["cover"] * 100, 1),
            "weak_cover": round(best["weak_cover"] * 100, 1), "strong_px": tot,
            "changed": any(r["key"] == key for r in summary["all_changed_images"]),
        })

    # 5 类位置一致性
    arr_cx = np.array([r[2] for r in cls5_rows])
    arr_cy = np.array([r[3] for r in cls5_rows])
    arr_s = np.array([r[5] for r in cls5_rows])
    med = [float(np.median(arr_cx)), float(np.median(arr_cy)), float(np.median(arr_s))]
    cls5_outliers = []
    for r in cls5_rows:
        dev = math.hypot((r[2] - med[0]) * 2500, (r[3] - med[1]) * 2480) * scale_const
        if dev > 60 or r[5] < med[2] * 0.65 or r[5] > med[2] * 1.5:
            cls5_outliers.append((r[0], r[1], round(dev, 1), r[2], r[3], r[4], r[5], r[6]))
    summary["cls5_stats"] = {"median_cx": med[0], "median_cy": med[1], "median_S640": med[2], "n": len(cls5_rows), "outliers": cls5_outliers}

    for c in (2, 3):
        tr, va = np.array(short_sc[("train", c)]), np.array(short_sc[("val", c)])
        summary["bimodal"][str(c)] = {
            "train_n": len(tr), "val_n": len(va),
            "train_med": round(float(np.median(tr)), 1), "val_med": round(float(np.median(va)), 1),
            "train_gt110_pct": round(float((tr > 110).mean() * 100), 1),
            "val_gt110_pct": round(float((va > 110).mean() * 100), 1),
        }
        at, av = np.array(short_sc_acc[("train", c)]), np.array(short_sc_acc[("val", c)])
        ut, uv = np.array(short_sc_un[("train", c)]), np.array(short_sc_un[("val", c)])
        summary["accepted_vs_unreviewed_bimodal"][str(c)] = {
            "acc_train_med": round(float(np.median(at)), 1) if len(at) else None,
            "acc_val_med": round(float(np.median(av)), 1) if len(av) else None,
            "acc_train_gt110_pct": round(float((at > 110).mean() * 100), 1) if len(at) else None,
            "acc_val_gt110_pct": round(float((av > 110).mean() * 100), 1) if len(av) else None,
            "un_train_med": round(float(np.median(ut)), 1) if len(ut) else None,
            "un_val_med": round(float(np.median(uv)), 1) if len(uv) else None,
        }

    out_p = ROOT / "review/halfway_audit_20261225.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 打印精简结论
    print("status:", summary["status_counts"])
    print("label_written_false:", len(summary["label_written_false"]), summary["label_written_false"][:5])
    print("state_vs_disk_mismatch:", len(summary["state_vs_disk_mismatch"]), summary["state_vs_disk_mismatch"][:5])
    print("api_status_diff:", len(summary["api_status_diff"]))
    print("all changed images (IoU<0.995 or dim>1% or angle>0.5):", len(summary["all_changed_images"]),
          "accepted:", len(summary["accepted_with_geom_change"]), "unreviewed:", len(summary["unreviewed_with_geom_change"]))
    print("warn counts all:", summary["warn_counts_all"], "hard:", len(summary["hard_items"]))
    print("bimodal:", summary["bimodal"])
    print("acc vs un bimodal:", summary["accepted_vs_unreviewed_bimodal"])
    print("\n--- accepted images with PAD_MISS or geom change ---")
    for r in summary["accepted_with_geom_change"]:
        if "PAD_MISS" in r["warn_codes"] or True:
            chg_str = []
            for c in r["box_changes"]:
                if c["iou"] < 0.995 or abs(c["dS_pct"]) > 1 or abs(c["dL_pct"]) > 1 or c["dAngle"] > 0.5:
                    chg_str.append(f"c{c['cls']} IoU={c['iou']} sh640={c['shift640']} L {c['L_old640']}->{c['L_new640']} S {c['S_old640']}->{c['S_new640']} pad {c['pad_cover_orig']}->{c['pad_cover_cur']} src={c['src']}")
            print(r["key"], r["status"], "warn=", r["warn_codes"],
                  "add=", r["added_boxes"], "rem=", r["removed_boxes"], " | ".join(chg_str))

    print("\n--- unreviewed with geom change ---")
    for r in summary["unreviewed_with_geom_change"]:
        chg_str = []
        for c in r["box_changes"]:
            if c["iou"] < 0.995 or abs(c["dS_pct"]) > 1 or abs(c["dL_pct"]) > 1 or c["dAngle"] > 0.5:
                chg_str.append(f"c{c['cls']} IoU={c['iou']} sh640={c['shift640']} S {c['S_old640']}->{c['S_new640']} pad->{c['pad_cover_cur']}")
        print(r["key"], r["status"], "warn=", r["warn_codes"], "add=", r["added_boxes"], "rem=", r["removed_boxes"], " | ".join(chg_str))

    print("\n--- all warnings on accepted images ---")
    for w in summary["warn_items"]:
        if w["status"] == "accepted":
            print(w["key"], w["codes"], w["msgs"])

    print("\n--- cls1 coverage (sorted) ---")
    for c in sorted(summary["cls1_report"], key=lambda x: x["cover"]):
        print(c)
    print("\n--- cls5 stats/outliers ---")
    print(summary["cls5_stats"])


if __name__ == "__main__":
    main()
