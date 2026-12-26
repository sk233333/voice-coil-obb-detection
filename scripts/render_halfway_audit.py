#!/usr/bin/env python
"""只读：为中期核查生成问题清单和前后对比拼图（不修改标签）。"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "obb_labeler"))
import qc_core as Q  # noqa: E402

OUT = ROOT / "review/halfway_audit_20261225"
OUT.mkdir(parents=True, exist_ok=True)

st = json.loads((ROOT / "review/human_labeler_state.json").read_text())
aud = json.loads((ROOT / "review/halfway_audit_20261225.json").read_text())
pad_cache = Q.PadCache(ROOT / "review/pad_hulls_cache.json", ROOT / "data/images")

COL = {0: (180, 180, 180), 1: (255, 0, 230), 2: (230, 150, 0), 3: (0, 140, 255), 4: (40, 200, 60), 5: (0, 210, 230)}
# OpenCV BGR: cls2 blue-ish -> (230,160,30); cls3 orange -> (30,150,240); cls4 green; cls1 magenta; cls5 yellow
COL = {0: (190, 190, 190), 1: (230, 40, 230), 2: (230, 150, 20), 3: (20, 140, 250), 4: (40, 200, 50), 5: (20, 210, 240)}


def wire_offset_metrics(polys, w, h, pads, im):
    _, weak, strong, _ = Q.build_maps(im)
    pmask = np.zeros((h, w), np.uint8)
    for s in ("L", "R"):
        hull = np.array(pads[s], np.int32)
        cv2.fillPoly(pmask, [hull], 1)
    pmask = cv2.dilate(pmask, np.ones((15, 15), np.uint8))
    wire_mask = (weak & (pmask == 0))
    out = []
    for b in polys:
        c = int(b["cls"])
        if c not in (2, 3, 4):
            out.append(None)
            continue
        px = np.array([[x * w, y * h] for x, y in b["poly"]], np.float32)
        (cx, cy), L, S, ang = Q.rect_dims_px(px)
        a = math.radians(ang)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        # local region around box expanded along long axis by 30%L and perpendicular by S
        pad_box = 20
        x0 = max(0, int(px[:, 0].min() - pad_box - S))
        x1 = min(w, int(px[:, 0].max() + pad_box + S))
        y0 = max(0, int(px[:, 1].min() - pad_box - S))
        y1 = min(h, int(px[:, 1].max() + pad_box + S))
        ys, xs = np.where(wire_mask[y0:y1, x0:x1] > 0)
        if len(xs) < 60:
            out.append({"wire_px_local": len(xs), "in_v_frac": None, "v_off_frac": None, "cu_in_frac": None})
            continue
        pts = np.stack([xs + x0 - cx, ys + y0 - cy], axis=1).astype(np.float32)
        uu, vv = pts @ u, pts @ v
        sel = np.abs(uu) <= (L / 2 + 0.15 * L)
        uu, vv = uu[sel], vv[sel]
        in_v = np.abs(vv) <= (S / 2)
        in_u = np.abs(uu) <= (L / 2)
        in_box = in_v & in_u
        # copper density inside box vs in a strip around it (local precision-like)
        # area of strip around box
        out.append({
            "wire_px_local": int(len(vv)),
            "in_v_frac": round(float(in_v.mean()), 3) if len(vv) else None,
            "v_off_frac": round(float(np.median(vv)) / max(S, 1), 3) if len(vv) else None,
            "cu_in_frac": round(float(in_box.mean()), 3) if len(vv) else None,
        })
    return out


def match_iou(p1, p2, w, h):
    a = np.array([[x * w, y * h] for x, y in p1], np.float32)
    b = np.array([[x * w, y * h] for x, y in p2], np.float32)
    ha, hb = Q.hull_of(a), Q.hull_of(b)
    inter = Q.inter_area(ha, hb)
    return inter / max(Q.poly_area_px(ha) + Q.poly_area_px(hb) - inter, 1.0)


# ---- 1. Extra checks across all 287 accepted ----
from concurrent.futures import ThreadPoolExecutor

acc_keys_list = [k for k in sorted(st["items"]) if st["items"][k]["status"] == "accepted"]


def _wire_job(key):
    it = st["items"][key]
    sp, fn = key.split("::")
    w, h = it["w"], it["h"]
    polys = it["polys"]
    im = cv2.imread(str(ROOT / "data/images" / sp / fn))
    wmet = wire_offset_metrics(polys, w, h, pad_cache.get(sp, fn), im)
    flags = []
    for i, wm in enumerate(wmet):
        if not wm:
            continue
        c = int(polys[i]["cls"])
        s640 = round((Q.rect_dims_px(np.array([[x * w, y * h] for x, y in polys[i]["poly"]], np.float32))[2]) * 640 / max(w, h), 1)
        if c in (2, 3):
            if wm["in_v_frac"] is not None and wm["in_v_frac"] < 0.65 and wm["wire_px_local"] > 400:
                flags.append((key, i, c, "wire_outside_width", wm, s640, it["status"]))
            elif wm["v_off_frac"] is not None and abs(wm["v_off_frac"]) > 0.28 and wm["wire_px_local"] > 400:
                flags.append((key, i, c, "wire_center_offset", wm, s640, it["status"]))
        if c == 4 and wm["in_v_frac"] is not None and wm["in_v_frac"] < 0.5 and wm["wire_px_local"] > 150:
            flags.append((key, i, c, "cls4_wire_lateral_miss", wm, s640, it["status"]))
    return key, flags


extra_flags = []
multi_same = []
cls_cnt_acc = Counter()
cls_cnt_acc_split = Counter()
with ThreadPoolExecutor(max_workers=8) as ex:
    for key, flags in ex.map(_wire_job, acc_keys_list):
        extra_flags.extend(flags)

for key in acc_keys_list:
    it = st["items"][key]
    polys = it["polys"]
    classes = [int(b["cls"]) for b in polys]
    for c in set(classes):
        cls_cnt_acc[c] += 1
        cls_cnt_acc_split[(it["split"], c)] += 1
    for c in (2, 3, 4):
        idxs = [i for i, b in enumerate(polys) if int(b["cls"]) == c]
        if len(idxs) > 1:
            pairs = []
            for ii in range(len(idxs)):
                for jj in range(ii + 1, len(idxs)):
                    i, j = idxs[ii], idxs[jj]
                    v = match_iou(polys[i]["poly"], polys[j]["poly"], w, h) if False else 0.0
                    v = match_iou(polys[i]["poly"], polys[j]["poly"], it["w"], it["h"])
                    pairs.append((i, j, round(v, 3)))
            multi_same.append((key, it["status"], c, len(idxs), pairs))

print("accepted images class-image counts:", {c: cls_cnt_acc[c] for c in range(6)})
print("accepted split class-image counts:", {f"{s}_{c}": cls_cnt_acc_split[(s, c)] for s in ("train", "val") for c in range(6)})
print("multi same-class (2/3/4) among accepted:", multi_same)
print("wire offset heuristic flags among accepted:", len(extra_flags))
for r in extra_flags:
    print("  wireflag:", r)
# also check unreviewed wire flags count just for info
print("max accepted C1 number:", max(int(k.split("::")[1].split("_")[1].split(".")[0]) for k in st["items"] if st["items"][k]["status"] == "accepted" and k.startswith("train")))
# accepted non-contiguous gaps
acc_keys = set(k for k, it in st["items"].items() if it["status"] == "accepted")
un_keys_sorted = sorted((k for k, it in st["items"].items() if it["status"] != "accepted" and k.startswith("train")), key=lambda k: int(k.split("::")[1].split("_")[1].split(".")[0]))
print("first 15 unreviewed train (by C1 num):", un_keys_sorted[:15])
print("unreviewed train count:", len(un_keys_sorted), "unreviewed val count:", sum(1 for k, it in st["items"].items() if it["status"] != "accepted" and k.startswith("val")))

# ---- Render helpers ----
def draw_polys(im, polys, scale_ox=0, scale_oy=0, w=2500, h=2480, target=None, colors=None, dashed_idx=None, thick=7):
    out = im.copy()
    for i, b in enumerate(polys):
        pts = np.array([[(x * w - scale_ox), (y * h - scale_oy)] for x, y in b["poly"]], np.int32)
        col = (colors[i] if colors else (255, 60, 60) if (target is not None and i == target) else COL[int(b["cls"])])
        cv2.polylines(out, [pts], True, col, thick, cv2.LINE_AA)
    return out


def fit_card(im, cw, ch, title1, title2="", title_color=(20, 20, 20)):
    th = 48 if title2 else 28
    s = min((cw - 8) / im.shape[1], (ch - th - 6) / im.shape[0])
    rs = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    card = np.full((ch, cw, 3), 250, np.uint8)
    ox = (cw - rs.shape[1]) // 2
    oy = th + (ch - th - rs.shape[0]) // 2
    card[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
    cv2.putText(card, title1, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, title_color, 2, cv2.LINE_AA)
    if title2:
        cv2.putText(card, title2, (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
    return card


def grid(cards, cols):
    if not cards:
        return None
    rows = (len(cards) + cols - 1) // cols
    ch, cw = cards[0].shape[:2]
    g = np.full((rows * ch, cols * cw, 3), 255, np.uint8)
    for i, c in enumerate(cards):
        r, cc = divmod(i, cols)
        g[r * ch:(r + 1) * ch, cc * cw:(cc + 1) * cw] = c
    return g


# A. All 23 changed images: full view current (red target / class others) + before/after crops per changed box
cards_full = []
cards_crop = []
def src_short(s):
    return {"manual_edit": "edit", "manual_move": "move", "manual_cls": "cls", "txt": "orig"}.get(s, str(s))


changed_keys = [r["key"] for r in aud["all_changed_images"]]
# Also include warning accepted not in changed
for w in aud["warn_items"]:
    if w["status"] == "accepted" and w["key"] not in changed_keys:
        changed_keys.append(w["key"])

for key in sorted(set(changed_keys), key=lambda k: int(k.split("::")[1].split("_")[1].split(".")[0])):
    it = st["items"][key]
    sp, fn = key.split("::")
    w, h = it["w"], it["h"]
    stem = fn.split(".")[0]
    im0 = cv2.LUT(cv2.imread(str(ROOT / "data/images" / sp / fn)), Q.LUT)
    polys = it["polys"]
    orig = it["orig"]
    # full: draw current solid + orig gray dashed-like thin
    vis = draw_polys(im0, orig, w=w, h=h, thick=4)
    for b in orig:
        pts = np.array([[x * w, y * h] for x, y in b["poly"]], np.int32)
        cv2.polylines(vis, [pts], True, (120, 120, 120), 3, cv2.LINE_AA)
    # overlay current bright
    for b in polys:
        pts = np.array([[x * w, y * h] for x, y in b["poly"]], np.int32)
        cv2.polylines(vis, [pts], True, COL[int(b["cls"])], 5, cv2.LINE_AA)
    cards_full.append(fit_card(vis, 340, 380, f"{stem} ({sp[:2]}) cls {it['cls_new'] if 'cls_new' in it else [int(b['cls']) for b in polys]}",
                              f"orig {[int(b['cls']) for b in orig]} warn={len([1]) and (','.join(sorted(set(x['code'] for x in Q.qc_polys(polys,w,h,pad_cache.get(sp,fn),sp,None)[2]))) or '-')}"))
    # find changed boxes indices
    rec = next((r for r in aud["all_changed_images"] if r["key"] == key), None)
    t_indices = []
    if rec:
        t_indices = [c["ni"] for c in rec["box_changes"] if c["iou"] < 0.995 or abs(c["dS_pct"]) > 1 or abs(c["dL_pct"]) > 1 or c["dAngle"] > 0.5]
        for ab in rec["added_boxes"]:
            if ab["ni"] not in t_indices:
                t_indices.append(ab["ni"])
    if not t_indices:
        # warn box idx from messages (#k)
        for m in Q.qc_polys(polys, w, h, pad_cache.get(sp, fn), sp, None)[2]:
            if m["idx"] not in t_indices:
                t_indices.append(m["idx"])
    if not t_indices:
        t_indices = list(range(len(polys)))
    for ti in t_indices:
        b = polys[ti]
        px = np.array([[x * w, y * h] for x, y in b["poly"]], np.float32)
        cx, cy = px[:, 0].mean(), px[:, 1].mean()
        # crop window at least 900px or 1.8x box size
        span = max(900, float(np.ptp(px[:, 0])) * 1.5, float(np.ptp(px[:, 1])) * 1.5)
        x0 = int(max(0, min(w - 1, cx - span / 2)))
        y0 = int(max(0, min(h - 1, cy - span / 2)))
        x1 = int(min(w, x0 + span))
        y1 = int(min(h, y0 + span))
        x0 = max(0, x1 - int(span))
        y0 = max(0, y1 - int(span))
        crop = im0[y0:y1, x0:x1]
        # draw original relevant boxes (overlap crop) in white thin
        for ob in orig:
            ox0, oy0 = min(x * w for x, y in ob["poly"]), min(y * h for x, y in ob["poly"])
            ox1, oy1 = max(x * w for x, y in ob["poly"]), max(y * h for x, y in ob["poly"])
            if ox1 >= x0 and ox0 <= x1 and oy1 >= y0 and oy0 <= y1:
                pts = np.array([[(x * w - x0), (y * h - y0)] for x, y in ob["poly"]], np.int32)
                cv2.polylines(crop, [pts], True, (255, 255, 255), 4, cv2.LINE_AA)
        # draw other current boxes light, target red thick
        for j, cb in enumerate(polys):
            pts = np.array([[(x * w - x0), (y * h - y0)] for x, y in cb["poly"]], np.int32)
            cv2.polylines(crop, [pts], True, (0, 0, 255) if j == ti else (180, 220, 255), 7 if j == ti else 3, cv2.LINE_AA)
        # find best orig match for metrics text
        best_o = max(orig, key=lambda ob: match_iou(ob["poly"], b["poly"], w, h))
        iou = match_iou(best_o["poly"], b["poly"], w, h)
        _, oL, oS, _ = Q.rect_dims_px(np.array([[x * w, y * h] for x, y in best_o["poly"]], np.float32))
        _, nL, nS, _ = Q.rect_dims_px(px)
        sc = 640 / max(w, h)
        m = Q.qc_polys([b], w, h, pad_cache.get(sp, fn), sp, None)[0][0]
        padtxt = f"pL{m['padL_cover']:.3f}" if b["cls"] == 2 else (f"pR{m['padR_cover']:.3f}" if b["cls"] == 3 else "")
        t2 = f"IoU={iou:.2f} L{oL*sc:.0f}->{nL*sc:.0f} S{oS*sc:.0f}->{nS*sc:.0f} {padtxt} (white=orig)"
        cards_crop.append(fit_card(crop, 380, 400, f"{stem} #{ti+1} cls={b['cls']} {src_short(b.get('src'))}", t2))

# save full & crop sheets (chunks of max 24 cards each to stay readable)
g = grid(cards_full, 4)
cv2.imwrite(str(OUT / "A_changed_full.jpg"), g)
for part in range(0, len(cards_crop), 12):
    cv2.imwrite(str(OUT / f"B_changed_crops_{part//12 + 1}.jpg"), grid(cards_crop[part:part + 12], 3))

# C. cls4 accepted images (all of them) to verify 4-class boxes on stray copper
cards_c4 = []
for key in sorted(st["items"]):
    it = st["items"][key]
    if it["status"] != "accepted" or not any(int(b["cls"]) == 4 for b in it["polys"]):
        continue
    sp, fn = key.split("::")
    w, h = it["w"], it["h"]
    im = cv2.LUT(cv2.imread(str(ROOT / "data/images" / sp / fn)), Q.LUT)
    polys = it["polys"]
    # draw all boxes; crop around all cls4 boxes
    c4 = [b for b in polys if int(b["cls"]) == 4]
    allp = np.concatenate([np.array([[x * w, y * h] for x, y in b["poly"]]) for b in c4], 0)
    cx, cy = allp[:, 0].mean(), allp[:, 1].mean()
    span = max(1100, float(allp[:, 0].max() - allp[:, 0].min()) + 300, float(allp[:, 1].max() - allp[:, 1].min()) + 300)
    x0 = int(max(0, min(w - 1, cx - span / 2))); y0 = int(max(0, min(h - 1, cy - span / 2)))
    x1 = int(min(w, x0 + span)); y1 = int(min(h, y0 + span))
    x0 = max(0, x1 - int(span)); y0 = max(0, y1 - int(span))
    crop = im[y0:y1, x0:x1].copy()
    for b in polys:
        pts = np.array([[(x * w - x0), (y * h - y0)] for x, y in b["poly"]], np.int32)
        cv2.polylines(crop, [pts], True, COL[int(b["cls"])], 5 if b in c4 else 3, cv2.LINE_AA)
    cards_c4.append(fit_card(crop, 340, 370, f"{fn.split('.')[0]} cls={ [int(b['cls']) for b in polys] } ({sp[:2]})", "green=4 blue=2 orange=3"))
cv2.imwrite(str(OUT / "C_cls4_accepted.jpg"), grid(cards_c4[:16], 4))
if len(cards_c4) > 16:
    cv2.imwrite(str(OUT / "C_cls4_accepted_2.jpg"), grid(cards_c4[16:32], 4))

# D. wire offset heuristic flagged crops (only changed or severe) with wire mask overlay
wire_cards = []
seen_w = set()
for key, idx, c, reason, wm, s640, status in extra_flags:
    if (key, idx) in seen_w:
        continue
    seen_w.add((key, idx))
    it = st["items"][key]
    sp, fn = key.split("::")
    w, h = it["w"], it["h"]
    im = cv2.imread(str(ROOT / "data/images" / sp / fn))
    _, weak, strong, _ = Q.build_maps(im)
    vis = cv2.LUT(im, Q.LUT)
    ov = vis.copy(); ov[weak > 0] = (0, 200, 255)
    vis = cv2.addWeighted(vis, 0.7, ov, 0.3, 0)
    b = it["polys"][idx]
    px = np.array([[x * w, y * h] for x, y in b["poly"]], np.float32)
    cx, cy = px[:, 0].mean(), px[:, 1].mean()
    span = max(1000, float(np.ptp(px[:, 0])) * 1.4, float(np.ptp(px[:, 1])) * 1.4)
    x0 = int(max(0, min(w - 1, cx - span / 2))); y0 = int(max(0, min(h - 1, cy - span / 2)))
    x1 = int(min(w, x0 + span)); y1 = int(min(h, y0 + span))
    x0 = max(0, x1 - int(span)); y0 = max(0, y1 - int(span))
    crop = vis[y0:y1, x0:x1]
    pts = np.array([[(x * w - x0), (y * h - y0)] for x, y in b["poly"]], np.int32)
    cv2.polylines(crop, [pts], True, (0, 0, 255), 7, cv2.LINE_AA)
    wire_cards.append(fit_card(crop, 360, 390, f"{fn.split('.')[0]} c{c} {reason} ({sp[:2]})", f"in_v={wm['in_v_frac']} v_off={wm['v_off_frac']} st={status[:3]}"))
if wire_cards:
    for part in range(0, len(wire_cards), 12):
        cv2.imwrite(str(OUT / f"D_wire_flags_{part//12 + 1}.jpg"), grid(wire_cards[part:part + 12], 3))

# E. Unreviewed warnings summary (what's left for second half)
un_warn = [w for w in aud["warn_items"] if w["status"] != "accepted"]
print("unreviewed warning images count:", len(un_warn))
from collections import Counter as _C
print("unreviewed warning codes (per img):", _C(code for w in un_warn for code in set(w["codes"])))
summary_render = {
    "n_changed_rendered": len(set(changed_keys)),
    "n_wire_cards": len(wire_cards),
    "multi_same_acc": multi_same,
    "wire_flags_acc": extra_flags,
    "un_warn_count": len(un_warn),
    "un_warn_codes": dict(_C(code for w in un_warn for code in set(w["codes"]))),
}
(OUT / "render_summary.json").write_text(json.dumps(summary_render, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved sheets to", OUT)
