#!/usr/bin/env python3
"""本地 OBB 标注审核服务（只监听 127.0.0.1）。

职责：
  - 读 candidates/<split>_candidates.json 作为规则候选
  - 提供提亮 JPEG 预览（缓存到 data/preview_jpg/<split>/）
  - 审核结果落盘 review/review_state.json
  - 接受时即写出 data/labels/<split>/<...>.txt（Ultralytics 命名：C1_xxxx.bmp.txt）
  - 拒绝时删除对应标签

用法：
    .venv/bin/python tools/annotator/server.py --candidates candidates/val_candidates.json
    .venv/bin/python tools/annotator/server.py --port 8000 --no-prewarm
"""
import argparse
import json
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")

app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------- geometry
def _shoelace(pts):
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
                   for i in range(n))) / 2.0


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_cross(p1, p2, q1, q2):
    d1, d2 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    d3, d4 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    return ((d1 > 0 > d2) or (d2 > 0 > d1)) and ((d3 > 0 > d4) or (d4 > 0 > d3))


def _self_intersect(pts):
    if len(pts) != 4:
        return False
    return _seg_cross(pts[0], pts[1], pts[2], pts[3]) or _seg_cross(pts[1], pts[2], pts[3], pts[0])


def _order_by_angle(pts):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def _clamp01(v):
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def clean_polys(raw):
    """校验并规范化候选框列表；任何非法输入抛 ValueError。"""
    out = []
    for i, p in enumerate(raw or []):
        if not isinstance(p, dict):
            raise ValueError(f"第 {i + 1} 个框格式错误")
        try:
            cls = int(p.get("cls"))
        except (TypeError, ValueError):
            raise ValueError(f"第 {i + 1} 个框 class 非法")
        if cls not in range(6):
            raise ValueError(f"第 {i + 1} 个框 class_id={cls} 越界(0~5)")
        pts = p.get("poly")
        if not isinstance(pts, (list, tuple)) or len(pts) != 4:
            raise ValueError(f"第 {i + 1} 个框必须有 4 个点")
        poly = []
        for q in pts:
            if not isinstance(q, (list, tuple)) or len(q) < 2:
                raise ValueError(f"第 {i + 1} 个框点格式错误")
            try:
                x, y = float(q[0]), float(q[1])
            except (TypeError, ValueError):
                raise ValueError(f"第 {i + 1} 个框坐标非数字")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"第 {i + 1} 个框坐标非法")
            poly.append([_clamp01(x), _clamp01(y)])
        if _self_intersect(poly):
            poly = _order_by_angle(poly)
        if _self_intersect(poly):
            raise ValueError(f"第 {i + 1} 个框四点自交，无法自动修正")
        if _shoelace(poly) < 1e-6:
            raise ValueError(f"第 {i + 1} 个框面积过小")
        out.append({
            "cls": cls,
            "poly": [[round(x, 6), round(y, 6)] for x, y in poly],
            "src": str(p.get("src", "manual"))[:40],
            "conf": float(p.get("conf", 1.0)) if isinstance(p.get("conf", 1.0), (int, float)) else 1.0,
        })
    return out


# ----------------------------------------------------------------------------- store
class Store:
    def __init__(self, cand_path, state_path, labels_dir, img_dir, preview_dir, preview_size=1600):
        self.cand_path = Path(cand_path)
        self.state_path = Path(state_path)
        self.labels_dir = Path(labels_dir)
        self.img_dir = Path(img_dir)
        self.preview_dir = Path(preview_dir)
        self.preview_size = preview_size
        self.lock = threading.RLock()
        self.preview_lock = threading.Lock()

        cand = json.loads(self.cand_path.read_text(encoding="utf-8"))
        self.split = cand.get("split") or "val"
        self.params = cand.get("params", {})
        self.order = []
        self.items = {}
        for it in cand["items"]:
            name = it["file"]
            key = it.get("id") or name  # train/val 可能有同名不同图，使用唯一 id 作键
            orig = clean_polys(it.get("candidates", []))
            self.items[key] = {
                "id": key,
                "file": name,
                "split": it.get("split", self.split),
                "w": int(it["w"]),
                "h": int(it["h"]),
                "features": it.get("features", {}),
                "hint": it.get("hint", ""),
                "flags": it.get("flags", []),
                "orig": orig,
                "polys": json.loads(json.dumps(orig)),
                "status": "pending",
                "note": "",
                "updated_at": None,
            }
            self.order.append(key)

        # 合并已有审核状态（保留 status/polys/note；orig 始终以最新候选为准）
        if self.state_path.exists():
            try:
                old = json.loads(self.state_path.read_text(encoding="utf-8"))
                for name, oit in (old.get("items") or {}).items():
                    if name not in self.items:
                        continue
                    cur = self.items[name]
                    if oit.get("status") in ("pending", "accepted", "rejected"):
                        cur["status"] = oit["status"]
                    if isinstance(oit.get("note"), str):
                        cur["note"] = oit["note"]
                    if oit.get("updated_at"):
                        cur["updated_at"] = oit["updated_at"]
                    if oit.get("polys") is not None:
                        try:
                            cur["polys"] = clean_polys(oit["polys"])
                        except ValueError:
                            cur["polys"] = json.loads(json.dumps(cur["orig"]))
            except Exception as e:  # 状态文件损坏时不阻塞启动
                print(f"[warn] 读取旧状态失败，忽略：{e}", flush=True)
        self.save()

    # ---- persistence
    def save(self):
        with self.lock:
            payload = {
                "split": self.split,
                "updated_at": now_str(),
                "items": self.items,
            }
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(self.state_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)

    # ---- paths
    def label_path(self, split, name):
        # Ultralytics: C1_1217.bmp.bmp -> C1_1217.bmp.txt
        base = name.rsplit(".", 1)[0]
        return self.labels_dir / split / (base + ".txt")

    def preview_path(self, split, name):
        return self.preview_dir / split / (name + ".jpg")

    # ---- labels
    def write_label(self, it):
        p = self.label_path(it["split"], it["file"])
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for b in it["polys"]:
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in b["poly"])
            lines.append(f"{b['cls']} {coords}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def remove_label(self, it):
        p = self.label_path(it["split"], it["file"])
        if p.exists():
            p.unlink()

    # ---- previews
    def make_preview(self, split, name):
        src = self.img_dir / split / name
        dst = self.preview_path(split, name)
        with self.preview_lock:
            if dst.exists():
                return dst
            im = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(f"无法读取原图: {src}")
            im = cv2.LUT(im, LUT)
            h, w = im.shape[:2]
            s = self.preview_size / max(h, w)
            if s < 1.0:
                im = cv2.resize(im, (int(round(w * s)), int(round(h * s))),
                                interpolation=cv2.INTER_AREA)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + f".{os.getpid()}.{threading.get_ident()}.tmp.jpg")
            cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            os.replace(tmp, dst)
            return dst

    def prewarm(self):
        n = len(self.order)
        for i, name in enumerate(self.order):
            it = self.items[name]
            dst = self.preview_path(it["split"], it["file"])
            if dst.exists():
                continue
            try:
                self.make_preview(it["split"], it["file"])
            except Exception as e:
                print(f"[prewarm] 失败 {name}: {e}", flush=True)
            if (i + 1) % 20 == 0:
                print(f"[prewarm] {i + 1}/{n}", flush=True)
        print(f"[prewarm] 完成 {n} 张预览", flush=True)

    # ---- stats
    def stats(self):
        s = {"pending": 0, "accepted": 0, "rejected": 0}
        for name in self.order:
            st = self.items[name]["status"]
            s[st] = s.get(st, 0) + 1
        return s

    def summary(self):
        items = {}
        for name in self.order:
            it = self.items[name]
            items[name] = {
                "id": name,
                "file": it["file"],
                "split": it.get("split", self.split),
                "status": it["status"],
                "n": len(it["polys"]),
                "classes": sorted({b["cls"] for b in it["polys"]}),
                "flags": it["flags"],
                "hint": it["hint"],
                "note": it["note"],
                "updated_at": it["updated_at"],
            }
        return {"split": self.split, "total": len(self.order), "order": self.order,
                "stats": self.stats(), "items": items}


STORE = None


# ----------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return render_template("index.html", split=STORE.split, params=STORE.params)


@app.get("/api/state")
def api_state():
    with STORE.lock:
        return jsonify(STORE.summary())


@app.get("/api/item/<path:name>")
def api_item(name):
    with STORE.lock:
        it = STORE.items.get(name)
        if it is None:
            abort(404)
        out = json.loads(json.dumps(it))
        out["label_exists"] = STORE.label_path(it["split"], it["file"]).exists()
        return jsonify(out)


@app.get("/preview/<path:name>")
def preview(name):
    with STORE.lock:
        it = STORE.items.get(name)
    if it is None:
        abort(404)
    try:
        dst = STORE.preview_path(it["split"], it["file"])
        if not dst.exists():
            STORE.make_preview(it["split"], it["file"])
    except FileNotFoundError:
        abort(404)
    return send_file(dst, mimetype="image/jpeg", max_age=86400, conditional=True)


def _apply(it, action, polys, note, status_restore=None):
    """在持锁状态下修改 item 并落盘。返回错误信息字符串或 None。"""
    if action == "accept":
        if not polys:
            return "没有框，不能接受；请先添加框或按 X 拒绝"
        cls = [b["cls"] for b in polys]
        if 0 in cls and len(polys) > 1:
            return "Normal_Coil 必须单独存在，请删除其它缺陷框"
        it["polys"] = polys
        it["note"] = note
        it["status"] = "accepted"
        STORE.write_label(it)
    elif action == "reject":
        it["polys"] = polys
        it["note"] = note
        it["status"] = "rejected"
        STORE.remove_label(it)
    elif action == "pending":
        it["polys"] = polys
        it["note"] = note
        it["status"] = "pending"
        STORE.remove_label(it)
    elif action == "restore":
        it["polys"] = polys
        it["note"] = note
        it["status"] = status_restore or "pending"
        if it["status"] == "accepted":
            STORE.write_label(it)
        else:
            STORE.remove_label(it)
    elif action == "reset":
        it["polys"] = json.loads(json.dumps(it["orig"]))
        it["status"] = "pending"
        STORE.remove_label(it)
    else:  # save：草稿编辑；已接受的图改了框则同步重写标签
        it["polys"] = polys
        it["note"] = note
        if it["status"] == "accepted":
            if polys:
                STORE.write_label(it)
            else:
                it["status"] = "pending"
                STORE.remove_label(it)
    it["updated_at"] = now_str()
    return None


@app.post("/api/item/<path:name>")
def api_item_post(name):
    data = request.get_json(force=True, silent=True) or {}
    action = str(data.get("action", "save"))
    if action not in ("save", "accept", "reject", "pending", "restore", "reset"):
        return jsonify({"ok": False, "error": f"未知 action: {action}"}), 400
    with STORE.lock:
        it = STORE.items.get(name)
        if it is None:
            return jsonify({"ok": False, "error": "未知文件"}), 404
        if action == "reset":
            polys = json.loads(json.dumps(it["orig"]))
        else:
            raw = data.get("polys", it["polys"])
            try:
                polys = clean_polys(raw)
            except ValueError as e:
                return jsonify({"ok": False, "error": str(e)}), 400
        note = data.get("note", it["note"])
        if not isinstance(note, str):
            note = it["note"]
        note = note[:500]
        err = _apply(it, action, polys, note, data.get("status"))
        if err:
            return jsonify({"ok": False, "error": err}), 400
        STORE.save()
        out = json.loads(json.dumps(it))
        out["label_exists"] = STORE.label_path(it["split"], it["file"]).exists()
        return jsonify({"ok": True, "item": out})


@app.post("/api/undo")
def api_undo():
    """撤销：把某个文件的 polys/status/note 恢复到之前快照。"""
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("file")
    status = data.get("status", "pending")
    if status not in ("pending", "accepted", "rejected"):
        status = "pending"
    with STORE.lock:
        it = STORE.items.get(name)
        if it is None:
            return jsonify({"ok": False, "error": "未知文件"}), 404
        try:
            polys = clean_polys(data.get("polys", it["polys"]))
        except ValueError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        note = data.get("note", "")
        if not isinstance(note, str):
            note = ""
        err = _apply(it, "restore", polys, note[:500], status)
        if err:
            return jsonify({"ok": False, "error": err}), 400
        STORE.save()
        return jsonify({"ok": True, "item": json.loads(json.dumps(it))})


@app.post("/api/rewrite-labels")
def api_rewrite_labels():
    """按 state 中所有 accepted 重写标签，并清掉非 accepted 的残留标签。"""
    with STORE.lock:
        written, removed = 0, 0
        for name in STORE.order:
            it = STORE.items[name]
            p = STORE.label_path(it["split"], it["file"])
            if it["status"] == "accepted" and it["polys"]:
                STORE.write_label(it)
                written += 1
            elif p.exists():
                p.unlink()
                removed += 1
        STORE.save()
        return jsonify({"ok": True, "written": written, "removed": removed})


def main():
    global STORE
    ap = argparse.ArgumentParser(description="本地 OBB 标注审核服务")
    ap.add_argument("--candidates", default=str(ROOT / "candidates" / "val_candidates.json"))
    ap.add_argument("--state", default=str(ROOT / "review" / "review_state.json"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--images-dir", default=str(ROOT / "data" / "images"))
    ap.add_argument("--preview-dir", default=str(ROOT / "data" / "preview_jpg"))
    ap.add_argument("--preview-size", type=int, default=1600)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-prewarm", action="store_true")
    args = ap.parse_args()

    STORE = Store(args.candidates, args.state, args.labels_dir, args.images_dir,
                  args.preview_dir, args.preview_size)
    print(f"[init] split={STORE.split} items={len(STORE.order)} stats={STORE.stats()}", flush=True)
    print(f"[init] state={STORE.state_path}", flush=True)
    print(f"[init] 标签目录={STORE.labels_dir}（按子目录 train/val 写入）", flush=True)

    if not args.no_prewarm:
        t = threading.Thread(target=STORE.prewarm, daemon=True)
        t.start()

    print(f"[ready] http://{args.host}:{args.port}/", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
