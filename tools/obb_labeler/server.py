#!/usr/bin/env python3
"""音圈 OBB 人工标注/复核网页服务（AnyLabeling 风格前端，防错增强版）。

与旧版的关键区别：
  1. 起始标签取 labels_v3（已修复 train 窄 / val 宽双峰错位），写入独立目录 data/labels_v4_human；
     绝不改动 labels_v2 / labels_v3，也不覆盖它们供历史实验复现。
  2. 纳入 data/images 下全部 700 张原始图（train 600 + val 100，覆盖当前全部训练原图）。
  3. 正式标签文件永不删除、永不被硬错误污染：
       - 1+5 共存、0 类混框等硬错误：草稿保存在 state，但不写入 txt，接口返回明确拦截原因；
       - 所有状态（未复核/已复核/待确认）切换都不会删除 txt；空标签写空 txt。
  4. 每次保存实时计算质检（按官方培训视频实测口径）：0/5 模板尺寸、2/3 窄框与焊盘基点、
     4 类贴线宽与含焊盘、跨框重叠、同类重复/疑似拆线；并提供 /api/audit 做整库审计与变更清单导出。
  5. /api/snap 提供"铜线走廊吸附"（PCA 方向 + 铜像素窄带，不并入旧框四角）：
     2/3 类保留用户框的焊盘端锚点、只沿铜线向外窄走廊延伸（不强并整片焊盘、不反向跨主线圈拉巨框），
     4 类只取线点贴线。

启动：
  .venv/bin/python tools/obb_labeler/server.py --port 8010
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import sys
sys.path.insert(0, str(HERE))
import qc_core as Q  # noqa: E402

app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # 静态资源每次取最新，避免浏览器缓存旧 JS
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def natural_key(name):
    m = re.search(r"C1_(\d+)", name)
    return (0, int(m.group(1)), name) if m else (1, 0, name)


def clamp_float(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


class Store:
    def __init__(self, labels_src, labels_dir, state_path, images_dir, preview_dir, pad_cache_path):
        self.labels_src = Path(labels_src)
        self.labels_dir = Path(labels_dir)
        self.state_path = Path(state_path)
        self.images_dir = Path(images_dir)
        self.preview_dir = Path(preview_dir)
        self.lock = threading.RLock()
        self.preview_locks = {}
        self._med_cache = (0.0, {})
        self._qcmemo = {}

        for sub in ("train", "val"):
            (self.labels_dir / sub).mkdir(parents=True, exist_ok=True)
        self.pad_cache = Q.PadCache(pad_cache_path, self.images_dir)

        # 211 精选训练清单（用于前端筛选标记；全部 700 张原图均已纳入）
        train211 = set()
        for lp in (ROOT / "runs/obb_v6/lists/v4_seed83_211.txt", ROOT / "runs/obb_v7/A.txt"):
            if lp.exists():
                for ln in lp.read_text().splitlines():
                    ln = ln.strip()
                    if ln:
                        train211.add(Path(ln).name)

        # 初始化全部 700 张图
        self.order = []
        self.items = {}
        entries = []
        for sp in ("train", "val"):
            for f in sorted((self.images_dir / sp).iterdir(), key=lambda p: natural_key(p.name)):
                if f.is_file() and not f.name.startswith("."):
                    entries.append((sp, f.name))
        # 并发读取尺寸（极快）
        from concurrent.futures import ThreadPoolExecutor
        def _size(pair):
            sp, fn = pair
            im = cv2.imread(str(self.images_dir / sp / fn))
            h, w = im.shape[:2]
            return sp, fn, w, h
        with ThreadPoolExecutor(max_workers=8) as ex:
            sizes = list(ex.map(_size, entries))

        for sp, fn, w, h in sizes:
            key = f"{sp}::{fn}"
            stem = fn.rsplit(".", 1)[0]
            src_lbl = self.labels_src / sp / (stem + ".txt")
            orig = Q.read_txt_polys(src_lbl) or []
            orig = Q.clean_polys(orig, w, h)
            self.order.append(key)
            self.items[key] = {
                "id": key, "file": fn, "split": sp, "w": w, "h": h,
                "in_211": fn in train211,
                "orig": orig, "polys": json.loads(json.dumps(orig)),
                "status": "unreviewed", "note": "", "updated_at": None,
                "label_written": True,
            }

        # 合并已有状态（重启不丢工作）
        if self.state_path.exists():
            try:
                old = json.loads(self.state_path.read_text(encoding="utf-8"))
                for k, oit in (old.get("items") or {}).items():
                    if k not in self.items:
                        continue
                    cur = self.items[k]
                    if oit.get("status") in ("unreviewed", "accepted", "flagged"):
                        cur["status"] = oit["status"]
                    cur["note"] = str(oit.get("note", ""))[:500]
                    cur["updated_at"] = oit.get("updated_at")
                    cur["label_written"] = bool(oit.get("label_written", True))
                    # 保留持久化状态里的固定初始基准 orig，避免 labels_v3 外部变动后重启导致 U 基准漂移
                    if oit.get("orig") is not None:
                        try:
                            cur["orig"] = Q.clean_polys(oit["orig"], cur["w"], cur["h"])
                        except ValueError:
                            pass
                    if oit.get("polys") is not None:
                        try:
                            cur["polys"] = Q.clean_polys(oit["polys"], cur["w"], cur["h"])
                        except ValueError:
                            pass
            except Exception as e:
                print(f"[warn] 读取旧 state 失败：{e}", flush=True)

        # 首次运行时从 labels_v3 初始化输出目录（不覆盖已有工作文件）
        for key in self.order:
            it = self.items[key]
            p = self.label_path(it["split"], it["file"])
            _, hard, _ = self.qc(it, it["polys"])
            if not p.exists() and not hard:
                self.write_label(it)
        # 首次启动把初始快照另存一份，便于日后 diff / 恢复
        snap = ROOT / "review/labels_v4_human_initial_snapshot"
        if not snap.exists():
            snap.mkdir(parents=True, exist_ok=True)
            for sp in ("train", "val"):
                shutil.copytree(self.labels_src / sp, snap / sp, dirs_exist_ok=True)

        self.save()

    # ---------------------------------------------------------------- persistence
    def save(self):
        with self.lock:
            payload = {"updated_at": now_str(), "items": self.items}
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(self.state_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.state_path)

    def label_path(self, split, name):
        return self.labels_dir / split / (name.rsplit(".", 1)[0] + ".txt")

    def write_label(self, it):
        p = self.label_path(it["split"], it["file"])
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for b in it["polys"]:
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in b["poly"])
            lines.append(f"{b['cls']} {coords}")
        txt = ("\n".join(lines) + "\n") if lines else ""
        tmp = p.with_name(p.name + f".{threading.get_ident()}.tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, p)

    # ---------------------------------------------------------------- QC helpers
    def medians(self):
        t, cache = self._med_cache
        if time.time() - t < 2.0:
            return cache
        vals = {}
        for key in self.order:
            it = self.items[key]
            sc = 640.0 / max(it["w"], it["h"])
            for b in it["polys"]:
                if int(b["cls"]) in (2, 3):
                    pts = [[x * it["w"], y * it["h"]] for x, y in b["poly"]]
                    _, _, spx, _ = Q.rect_dims_px(pts)
                    vals.setdefault((it["split"], int(b["cls"])), []).append(spx * sc)
        out = {f"{sp}_{c}": float(np.median(v)) for (sp, c), v in vals.items() if v}
        self._med_cache = (time.time(), out)
        return out

    def qc(self, it, polys):
        key = it["id"]
        sig = json.dumps([[b["cls"], b["poly"]] for b in polys], separators=(",", ":"))
        hit = self._qcmemo.get(key)
        if hit and hit[0] == sig:
            return hit[1], hit[2], hit[3]
        pads = self.pad_cache.get(it["split"], it["file"])
        res = Q.qc_polys(polys, it["w"], it["h"], pads, it["split"], self.medians())
        self._qcmemo[key] = (sig, res[0], res[1], res[2])
        return res

    def public_item(self, it):
        metrics, hard, warns = self.qc(it, it["polys"])
        pads = self.pad_cache.get(it["split"], it["file"])
        d = json.loads(json.dumps(it))
        d.update({
            "metrics": metrics, "hard_errors": hard, "warnings": warns,
            "pads": pads,
            "label_exists": self.label_path(it["split"], it["file"]).exists(),
        })
        return d

    def brief(self, it):
        # 列表轻量信息（不含大数组 pads/metrics，但给每框警告计数）
        metrics, hard, warns = self.qc(it, it["polys"])
        return {
            "id": it["id"], "file": it["file"], "split": it["split"],
            "status": it["status"], "note": it["note"],
            "classes": sorted({int(b["cls"]) for b in it["polys"]}),
            "n": len(it["polys"]), "warn": len(warns), "hard": len(hard),
            "warn_codes": sorted({w["code"] for w in warns}),
            "max_short640": max([m["short640"] for m in metrics if m["cls"] in (2, 3)] or [0]),
            "label_written": it.get("label_written", True), "in_211": it["in_211"],
            "batch05": any(b.get("src") == "batch_official_tpl" for b in it["polys"]),
            "updated_at": it["updated_at"],
        }

    def summary(self):
        st = {"unreviewed": 0, "accepted": 0, "flagged": 0}
        n_warn = n_hard = 0
        items = {}
        for k in self.order:
            b = self.brief(self.items[k])
            st[b["status"]] += 1
            if b["warn"]:
                n_warn += 1
            if b["hard"] or not b["label_written"]:
                n_hard += 1
            items[k] = b
        return {"total": len(self.order), "order": self.order, "status_counts": st,
                "n_warn_images": n_warn, "n_hard_images": n_hard, "items": items,
                "labels_dir": str(self.labels_dir.relative_to(ROOT))}

    # ---------------------------------------------------------------- preview
    def preview_path(self, it):
        return self.preview_dir / it["split"] / (it["file"] + ".jpg")

    def make_preview(self, it):
        dst = self.preview_path(it)
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        lk = self.preview_locks.setdefault(it["id"], threading.Lock())
        with lk:
            if dst.exists() and dst.stat().st_size > 0:
                return dst
            src = self.images_dir / it["split"] / it["file"]
            im = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(str(src))
            im = cv2.LUT(im, Q.LUT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + f".{threading.get_ident()}.tmp.jpg")
            cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
            os.replace(tmp, dst)
            return dst

    def make_copper_overlay(self, it):
        dst = self.preview_dir / "copper" / it["split"] / (it["file"] + ".png")
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        src = self.images_dir / it["split"] / it["file"]
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(str(src))
        _, weak, strong, _ = Q.build_maps(im)
        h, w = weak.shape
        small_w, small_h = w // 2, h // 2
        rgba = np.zeros((small_h, small_w, 4), np.uint8)
        wm = cv2.resize(weak.astype(np.uint8), (small_w, small_h), interpolation=cv2.INTER_AREA) > 0.25
        sm = cv2.resize(strong.astype(np.uint8), (small_w, small_h), interpolation=cv2.INTER_AREA) > 0.3
        rgba[wm] = (255, 80, 255, 200)      # 弱铜色：品红
        rgba[sm] = (0, 240, 255, 235)       # 强铜色：亮黄
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{threading.get_ident()}.tmp.png")
        cv2.imwrite(str(tmp), rgba)
        os.replace(tmp, dst)
        return dst

    def prewarm(self):
        from concurrent.futures import ThreadPoolExecutor
        todo = [self.items[k] for k in self.order if not self.preview_path(self.items[k]).exists()]
        print(f"[prewarm] 全分辨率提亮预览待生成 {len(todo)}/{len(self.order)}", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(self.make_preview, todo))
        print("[prewarm] 全分辨率提亮预览完成", flush=True)

    # ---------------------------------------------------------------- snap
    def snap(self, it, cls, poly):
        """铜线走廊吸附：不并入旧四角，只用铜色像素 + 方向线带 + 焊盘凸包。"""
        src = self.images_dir / it["split"] / it["file"]
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        h, w = it["h"], it["w"]
        b_lut, weak, strong, pads = Q.build_maps(im)
        # 排除银白焊盘内部像素对线芯角度的干扰（焊盘点后面单独并入）
        mx = b_lut.max(2).astype(np.int16)
        mn = b_lut.min(2).astype(np.int16)
        silver = (mn > 132) & ((mx - mn) < 50)

        px = np.array([[x * w, y * h] for x, y in poly], np.float32)
        (cx, cy), long_, short_, ang = Q.rect_dims_px(px)
        a0 = math.radians(ang)
        u0 = np.array([math.cos(a0), math.sin(a0)])

        ys, xs = np.nonzero(weak & (~silver))
        cu = np.stack([xs, ys], 1).astype(np.float32)
        if len(cu) < 30:
            return None, "图像内铜色像素太少，无法吸附，请手动框选"
        c0 = np.array([cx, cy])
        rel = cu - c0
        along = rel @ u0
        perp = rel @ np.array([-u0[1], u0[0]])
        half_band0 = min(max(short_ * 0.6, 45), 130)
        sel = (np.abs(perp) <= half_band0) & (np.abs(along) <= long_ / 2 + 500)
        if int(sel.sum()) < 25:
            return None, "当前框附近铜色像素太少，请先把框拖到铜线上再吸附"

        # 主轴方向精修：只用原框中心线 ±32px 窄走廊内的像素做 SVD，避免邻线/焊盘把方向拉偏
        v0 = np.array([-u0[1], u0[0]])
        perp0 = (cu - c0) @ v0
        along0 = (cu - c0) @ u0
        core_sel = (np.abs(perp0) <= 32) & (np.abs(along0) <= max(long_ * 0.5 + 120, 220))
        sub = cu[core_sel].astype(np.float64)
        if len(sub) < 20:
            sub = cu[sel].astype(np.float64)
        mean = sub.mean(0)
        uu, ss, vt = np.linalg.svd(sub - mean, full_matrices=False)
        u = vt[0] / (np.linalg.norm(vt[0]) + 1e-9)
        if np.dot(u, u0) < 0:
            u = -u
        ang_u = math.degrees(math.atan2(u[1], u[0]))
        if abs((ang_u - ang + 90) % 180 - 90) > 25:
            u = u0
        v = np.array([-u[1], u[0]])
        # 横向偏移只取窄带内像素的中位偏移（稳健），不沿轴向平移中心
        t_off = float(np.median((cu - c0) @ v))
        center = c0 + clamp_float(t_off, -30.0, 30.0) * v

        # 窄带取点：带宽 max(22, short*0.2)，沿主轴连续延伸（允许跨 ≤8 个空 bin=256px 的间断）
        band = min(max(short_ * 0.2, 22), 40)
        rel2 = cu - center
        s = rel2 @ u
        t = rel2 @ v
        inband = np.abs(t) <= band
        sb, pb = s[inband], cu[inband]
        maxext = max(2800, long_ * 2)
        step = 32
        nb = int(2 * maxext // step) + 4
        bidx_all = np.floor((sb + maxext) / step).astype(int)
        ok = (bidx_all >= 0) & (bidx_all < nb)
        cnt = np.bincount(bidx_all[ok], minlength=nb)
        # 以原框中心 s_center 所在 bin 为起点
        s_center = float((c0 - center) @ u)
        b0 = int(np.floor((s_center + maxext) / step))
        b0 = max(0, min(nb - 1, b0))
        # 若起点 bin 附近 ±5 bin 内有更高密度，吸附到最近峰值 bin
        local_lo, local_hi = max(0, b0 - 6), min(nb, b0 + 7)
        cand = [bb for bb in range(local_lo, local_hi) if cnt[bb] >= 4]
        if cand:
            b0 = min(cand, key=lambda bb: abs(bb - b0))
        chosen_bins = set()
        if cnt[b0] >= 2 or cand:
            max_reach = max(long_ * 0.5 + 700, 1300)
            for direction in (-1, 1):
                gap = 0
                bb = b0
                while 0 <= bb < nb and abs(bb - b0) * step <= max_reach:
                    if cnt[bb] >= 3:
                        chosen_bins.add(bb)
                        gap = 0
                    else:
                        gap += 1
                        if gap > 8:
                            break
                    bb += direction
        keep = np.zeros(len(sb), bool)
        if chosen_bins:
            keep = np.isin(bidx_all, list(chosen_bins))
        line_pts = pb[keep]
        if len(line_pts) < 15:
            line_pts = cu[sel]

        margin = 22 if cls == 4 else 25
        if cls in (2, 3):
            # 官方口径：2/3 以焊盘为基点 + 向外伸出的铜线，不强并整片焊盘凸包。
            # u 方向调整为“从焊盘指向框外侧”，保留用户框靠焊盘一端短边作为起点，只向外沿铜线窄走廊延伸。
            pad_hull = np.asarray(pads["L"] if cls == 2 else pads["R"], np.float64).reshape(-1, 2)
            pad_c = pad_hull.mean(0)
            uo = u.copy()
            if float(np.dot(uo, c0 - pad_c)) < 0:
                uo = -uo
            vo = np.array([-uo[1], uo[0]])
            s_user = px @ uo
            s_min_user = float(np.min(s_user))   # 用户框靠焊盘一端短边的轴向位置

            lp = line_pts.astype(np.float64)
            t_ref = float(np.median(lp @ vo))
            half_w = min(max(short_ * 0.18, 35.0), 75.0)
            cand = pb.astype(np.float64)
            t_all = cand @ vo
            s_all = cand @ uo
            sel_out = (s_all >= s_min_user - 40.0) & (np.abs(t_all - t_ref) <= half_w)
            cs = s_all[sel_out]
            ct = t_all[sel_out]
            if len(cs) < 10:
                cs, ct = line_pts.astype(np.float64) @ uo, line_pts.astype(np.float64) @ vo
            t_med = float(np.median(ct))
            p2_s = float(np.percentile(cs, 2))
            s_begin = max(s_min_user - 90.0, min(s_min_user, p2_s))

            # 从焊盘锚点向外逐 bin 找连续铜线端点（允许 ≤6 个 32px bin 间断，最大外伸跨度封顶防拉巨框）
            max_span = min(max(long_ * 0.6 + 500.0, 950.0), 1500.0)
            step_o = 32.0
            nb_o = int(max_span // step_o) + 2
            idx_rel = np.floor((cs - s_min_user) / step_o).astype(int)
            okb = (idx_rel >= 0) & (idx_rel < nb_o)
            cnt_o = np.bincount(idx_rel[okb], minlength=nb_o)
            start_bin = max(0, int(np.floor((s_begin - s_min_user) / step_o)))
            last_bin = start_bin
            gap = 0
            for bb in range(start_bin, nb_o):
                if cnt_o[bb] >= 3:
                    last_bin = bb
                    gap = 0
                else:
                    gap += 1
                    if gap > 6:
                        break
            s_limit = s_min_user + (last_bin + 1) * step_o
            sel_span = (cs >= s_begin) & (cs <= s_limit)
            s_end = float(cs[sel_span].max()) + margin if int(sel_span.sum()) > 0 else s_begin + min(long_, 600.0)
            s_end = min(s_end, s_min_user + max_span)
            t_sel = ct[(cs >= s_begin) & (cs <= s_end)]
            if len(t_sel) >= 10:
                t5, t95 = np.percentile(t_sel, [5, 95])
                s_new_w = float(t95 - t5) + 2 * margin
            else:
                s_new_w = float(short_)
            s_new_w = min(max(s_new_w, 90.0), 200.0)  # 官方实测整图短边约 88~180px（22~46px@640），上限 200 留裕量

            L_new = max(s_end - s_begin, 80.0)
            s_mid = s_begin + L_new / 2.0
            c_new = s_mid * uo + t_med * vo
            ang_u = math.degrees(math.atan2(uo[1], uo[0])) % 180.0
            box = np.array(Q.rect_from_dims(c_new[0], c_new[1], L_new, s_new_w, ang_u), np.float32)
            box = np.array(Q.rectify_quad_px(box, w, h), np.float32)
        else:
            box = Q.box_from_pts(line_pts, margin, w, h)

        norm = [[round(min(max(float(x / w), 0.0), 1.0), 6),
                 round(min(max(float(y / h), 0.0), 1.0), 6)] for x, y in box]
        (ncx, ncy), nl, ns, na = Q.rect_dims_px(box)
        shortened = bool(nl < 0.8 * long_)
        return {"poly": norm, "line_pixels": int(len(line_pts)),
                "long_px": round(nl, 1), "short_px": round(ns, 1), "angle": round(na, 1),
                "old_long_px": round(long_, 1), "shortened": shortened,
                "tip": (f"注意：吸附后长 {nl:.0f}px 明显短于原框 {long_:.0f}px（长线弯曲/遮挡时会截断），"
                        "请核对两端是否漏线；不理想可 Ctrl+Z 撤销") if shortened else ""}, None

    # ---------------------------------------------------------------- audit
    def audit(self, save_files=True):
        st = {"unreviewed": 0, "accepted": 0, "flagged": 0}
        per_short = {}
        per_cls_cnt = {"train": {}, "val": {}}
        hard_list, pad_miss_list = [], []
        warn_cnt = {}
        bimodal_info = {}
        diff_stats = {"几何修改": 0, "类别修改": 0, "新增框": 0, "删除框": 0, "未变化框": 0}
        change_rows = []

        for key in self.order:
            it = self.items[key]
            st[it["status"]] += 1
            sp, w, h = it["split"], it["w"], it["h"]
            metrics, hard, warns = self.qc(it, it["polys"])
            if hard:
                hard_list.append(f"{sp}/{it['file']}: {hard[0]}")
            for b in it["polys"]:
                c = int(b["cls"])
                per_cls_cnt[sp][c] = per_cls_cnt[sp].get(c, 0) + 1
            for m in metrics:
                if m["cls"] in (2, 3):
                    per_short.setdefault((sp, m["cls"]), []).append(m["short640"])
            for wd in warns:
                warn_cnt[wd["code"]] = warn_cnt.get(wd["code"], 0) + 1
                if wd["code"] == "PAD_FAR":
                    pad_miss_list.append(f"{sp}/{it['file']} {wd['msg']}")

            # 与 labels_v3 原标签对比（贪心 IoU 匹配）
            orig = it["orig"]
            used_o, used_n = set(), set()
            pairs = []
            for oi, ob in enumerate(orig):
                for ni, nb in enumerate(it["polys"]):
                    ha = Q.hull_of(np.array([[x * w, y * h] for x, y in ob["poly"]], np.float32))
                    hb = Q.hull_of(np.array([[x * w, y * h] for x, y in nb["poly"]], np.float32))
                    ia = Q.inter_area(ha, hb)
                    un = Q.poly_area_px(ha) + Q.poly_area_px(hb) - ia
                    iou = ia / un if un > 0 else 0
                    pairs.append((iou, oi, ni))
            pairs.sort(reverse=True)
            for iou, oi, ni in pairs:
                if oi in used_o or ni in used_n or iou < 0.35:
                    continue
                used_o.add(oi)
                used_n.add(ni)
                oc, nc = int(orig[oi]["cls"]), int(it["polys"][ni]["cls"])
                if oc != nc:
                    kind = "类别修改"
                elif iou < 0.97:
                    kind = "几何修改"
                else:
                    kind = "未变化框"
                diff_stats[kind] += 1
                if kind != "未变化框":
                    change_rows.append([f"{sp}/{it['file']}", kind, oc, nc,
                                        f"{iou:.3f}", it["note"]])
            diff_stats["新增框"] += len(it["polys"]) - len(used_n)
            diff_stats["删除框"] += len(orig) - len(used_o)
            for ni, nb in enumerate(it["polys"]):
                if ni not in used_n:
                    change_rows.append([f"{sp}/{it['file']}", "新增框", "", int(nb["cls"]), "", it["note"]])
            for oi, ob in enumerate(orig):
                if oi not in used_o:
                    change_rows.append([f"{sp}/{it['file']}", "删除框", int(ob["cls"]), "", "", it["note"]])

        for c in (2, 3):
            mt = float(np.median(per_short[("train", c)])) if per_short.get(("train", c)) else 0
            mv = float(np.median(per_short[("val", c)])) if per_short.get(("val", c)) else 0
            bimodal_info[c] = {"train_med": round(mt, 1), "val_med": round(mv, 1),
                               "diff": round(abs(mt - mv), 1),
                               "ok": abs(mt - mv) <= Q.BIMODAL_DIFF_MAX}

        ok = (not hard_list
              and all(v["ok"] for v in bimodal_info.values()))
        summary = {
            "time": now_str(), "ok": ok,
            "status_counts": st, "hard_items": hard_list,
            "pad_far_count": len(pad_miss_list), "pad_miss_count": len(pad_miss_list),
            "pad_miss_samples": pad_miss_list[:20],
            "bimodal": bimodal_info, "box_counts": per_cls_cnt,
            "soft_warning_counts": warn_cnt, "diff_vs_labels_v3": diff_stats,
        }

        if save_files:
            md = ROOT / "review/label_audit_latest.md"
            L = ["# labels_v4_human 标签审计报告", "",
                 f"- 时间：{summary['time']}",
                 f"- 标签目录：`{self.labels_dir.relative_to(ROOT)}`",
                 f"- 总体硬项结论：**{'PASS（硬项通过；尺寸与重叠软提醒需人工参考）' if ok else '存在硬项问题'}**", "",
                 "## 复核进度", "",
                 f"- 已复核 {st['accepted']} / 700，待确认 {st['flagged']}，未复核 {st['unreviewed']}", "",
                 "## 关键防错指标", "",
                 f"- 1+5 共存 / 0 类混框（硬错误）图片数：{len(hard_list)}",
                 f"- 2/3 类与对应焊盘几乎不接触的框数（PAD_FAR，软提示）：{len(pad_miss_list)}",
                 f"- 2 类短边中位数 train/val：{bimodal_info[2]['train_med']} / {bimodal_info[2]['val_med']} px@640（差 {bimodal_info[2]['diff']} px）",
                 f"- 3 类短边中位数 train/val：{bimodal_info[3]['train_med']} / {bimodal_info[3]['val_med']} px@640（差 {bimodal_info[3]['diff']} px）",
                 f"- 相对初始基准的改动：{diff_stats}",
                 f"- 软提示统计（0/5 尺寸、2/3 宽窄、4 类含焊盘、框重叠等，非硬错误）：{warn_cnt}", ""]
            if hard_list:
                L += ["## 硬错误明细（这些图的新框尚未写入 txt）", ""] + [f"- {s}" for s in hard_list] + [""]
            if pad_miss_list:
                L += ["## 与焊盘接触不足样例（软提示）", ""] + [f"- {s}" for s in pad_miss_list] + [""]
            md.write_text("\n".join(L), encoding="utf-8")

            csvp = ROOT / "review/label_changes_vs_v3.csv"
            with csvp.open("w", newline="", encoding="utf-8-sig") as f:
                wcsv = csv.writer(f)
                wcsv.writerow(["image", "change_type", "old_cls", "new_cls", "match_iou", "note"])
                wcsv.writerows(change_rows)
            summary["report_md"] = str(md.relative_to(ROOT))
            summary["changes_csv"] = str(csvp.relative_to(ROOT))
        return summary


STORE = None


@app.get("/")
def index():
    return render_template("index.html", labels_dir=str(STORE.labels_dir.relative_to(ROOT)))


@app.get("/api/state")
def api_state():
    with STORE.lock:
        return jsonify(STORE.summary())


@app.get("/api/item/<path:key>")
def api_item(key):
    with STORE.lock:
        it = STORE.items.get(key)
        if it is None:
            abort(404)
        return jsonify(STORE.public_item(it))


@app.post("/api/item/<path:key>")
def api_item_post(key):
    data = request.get_json(force=True, silent=True) or {}
    action = str(data.get("action", "save"))
    if action not in ("save", "accept", "flag", "unreview", "reset"):
        return jsonify({"ok": False, "error": f"未知 action: {action}"}), 400

    with STORE.lock:
        it = STORE.items.get(key)
        if it is None:
            return jsonify({"ok": False, "error": "未知图片"}), 404
        if action == "reset":
            polys = json.loads(json.dumps(it["orig"]))
            for b in polys:
                b["src"] = "reset_v3"
        else:
            raw = data.get("polys", it["polys"])
            try:
                polys = Q.clean_polys(raw, it["w"], it["h"])
            except ValueError as e:
                return jsonify({"ok": False, "error": str(e), "fatal": True}), 400

        note = data.get("note", it["note"])
        if not isinstance(note, str):
            note = it["note"]
        it["polys"] = polys
        it["note"] = note[:500]
        it["updated_at"] = now_str()

        metrics, hard, warns = STORE.qc(it, polys)
        label_written = False
        if not hard:
            STORE.write_label(it)
            label_written = True
        it["label_written"] = label_written

        if action == "reset":
            it["status"] = "unreviewed"
        elif action == "accept":
            it["status"] = "accepted" if not hard else "unreviewed"
        elif action == "flag":
            it["status"] = "flagged"
        elif action == "unreview":
            it["status"] = "unreviewed"
        else:
            st_req = data.get("status")
            if st_req in ("unreviewed", "accepted", "flagged"):
                it["status"] = "unreviewed" if (st_req == "accepted" and hard) else st_req

        STORE.save()
        pads = STORE.pad_cache.get(it["split"], it["file"])
        out = json.loads(json.dumps(it))
        out.update({"metrics": metrics, "hard_errors": hard, "warnings": warns,
                    "pads": pads, "label_exists": STORE.label_path(it["split"], it["file"]).exists()})
        return jsonify({"ok": True, "label_written": label_written, "item": out,
                        "brief": STORE.brief(it), "summary": STORE.summary()})


@app.post("/api/snap")
def api_snap():
    data = request.get_json(force=True, silent=True) or {}
    key = data.get("id")
    cls = int(data.get("cls", -1))
    with STORE.lock:
        it = STORE.items.get(key)
    if it is None or cls not in range(6):
        return jsonify({"ok": False, "error": "参数错误"}), 400
    try:
        poly = data["poly"]
        res, err = STORE.snap(it, cls, poly)
        if err:
            return jsonify({"ok": False, "error": err}), 200
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": f"吸附失败：{e}"}), 200


@app.get("/api/audit")
def api_audit():
    save = request.args.get("save", "1") != "0"
    with STORE.lock:
        return jsonify(STORE.audit(save_files=save))


@app.get("/preview/<path:key>")
def preview(key):
    with STORE.lock:
        it = STORE.items.get(key)
    if it is None:
        abort(404)
    try:
        dst = STORE.make_preview(it)
    except FileNotFoundError:
        abort(404)
    return send_file(dst, mimetype="image/jpeg", max_age=3600, conditional=True)


@app.get("/raw/<path:key>")
def raw_img(key):
    with STORE.lock:
        it = STORE.items.get(key)
    if it is None:
        abort(404)
    return send_file(STORE.images_dir / it["split"] / it["file"], mimetype="image/bmp", conditional=True)


@app.get("/copper/<path:key>")
def copper(key):
    with STORE.lock:
        it = STORE.items.get(key)
    if it is None:
        abort(404)
    dst = STORE.make_copper_overlay(it)
    return send_file(dst, mimetype="image/png", max_age=3600, conditional=True)


def main():
    global STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-src", default=str(ROOT / "data/labels_v3"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data/labels_v4_human"))
    ap.add_argument("--state", default=str(ROOT / "review/human_labeler_state.json"))
    ap.add_argument("--images-dir", default=str(ROOT / "data/images"))
    ap.add_argument("--preview-dir", default=str(ROOT / "data/preview_full_obb"))
    ap.add_argument("--pad-cache", default=str(ROOT / "review/pad_hulls_cache.json"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()

    STORE = Store(args.labels_src, args.labels_dir, args.state, args.images_dir,
                  args.preview_dir, args.pad_cache)
    # 预热焊盘缓存缺失项
    for k in STORE.order:
        it = STORE.items[k]
        STORE.pad_cache.get(it["split"], it["file"])
    STORE.pad_cache.save()
    print(f"[init] 共 {len(STORE.order)} 张图，标签输出目录={STORE.labels_dir}（labels_v3 未改动）", flush=True)

    t = threading.Thread(target=STORE.prewarm, daemon=True)
    t.start()
    print(f"[ready] http://{args.host}:{args.port}/", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
