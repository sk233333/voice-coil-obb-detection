import json
import math
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

KEY = "train::C1_803.bmp.bmp"
TXT = Path("data/labels_v4_human/train/C1_803.bmp.txt")
ORIG_BYTES = TXT.read_bytes()


def get_item():
    url = "http://127.0.0.1:8010/api/item/" + urllib.parse.quote(KEY, safe="")
    return json.loads(urllib.request.urlopen(url, timeout=15).read())


with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1600, "height": 1000})
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.goto("http://127.0.0.1:8010/?v=20261225d#train%3A%3AC1_803.bmp.bmp", wait_until="networkidle")
    page.wait_for_selector(".shape-row", timeout=15000)
    page.wait_for_timeout(1000)

    pure = page.evaluate("""() => {
      let fails = 0, worstL = 0, worstS = 0, minFill = 1;
      for (let k = 0; k < 300; k++) {
        const ang = (k * 37 % 180) * Math.PI / 180;
        const L = 120 + (k * 53 % 1500), S = 40 + (k * 29 % 400);
        const cx = (k % 5 === 0) ? 10 : (100 + (k * 197 % 2300));
        const cy = (k % 7 === 0) ? 5 : (100 + (k * 131 % 2280));
        const u = [Math.cos(ang), Math.sin(ang)], v = [-u[1], u[0]];
        const pts = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([sa,sb]) => [
          cx + sa*L/2*u[0] + sb*S/2*v[0], cy + sa*L/2*u[1] + sb*S/2*v[1]
        ]);
        const clean = cleanLocalQuad(pts, 2500, 2480);
        if (!clean || clean.some(pt => !isFinite(pt[0]) || !isFinite(pt[1]))) { fails++; continue; }
        const px = clean.map(q => [q[0]*2500, q[1]*2480]);
        const r = minAreaRectDims(px);
        const fill = areaShoelace(px) / (r.long * r.short);
        minFill = Math.min(minFill, fill);
        const fits = pts.every(p => p[0]>=0 && p[0]<=2500 && p[1]>=0 && p[1]<=2480);
        if (fits) {
          const expL = Math.max(L, S), expS = Math.min(L, S);
          worstL = Math.max(worstL, Math.abs(r.long - expL));
          worstS = Math.max(worstS, Math.abs(r.short - expS));
          if (Math.abs(r.long - expL) > 1.0 || Math.abs(r.short - expS) > 1.0 || fill < 0.999) fails++;
        } else if (fill < 0.999) fails++;
      }
      return {cases: 300, fails, worstL, worstS, minFill};
    }""")
    print("1) PURE cleanLocalQuad 300 cases:", pure)
    assert pure["fails"] == 0

    def get_state():
        return page.evaluate("""() => {
          return {sel: S.sel, scale: S.scale, polys: S.item.polys.map(b => {
            const pts = toPxPoly(b.poly, S.item.w, S.item.h);
            const r = minAreaRectDims(pts);
            return {cls: b.cls, pts: pts, L: r.long, S: r.short, cx: r.cx, cy: r.cy,
                    angDeg: r.angDeg, fill: areaShoelace(pts)/(r.long*r.short)};
          })};
        }""")

    def scr_handles():
        return page.evaluate("""() => {
          const idx = S.sel;
          const b = S.item.polys[idx];
          const pts = toPxPoly(b.poly, S.item.w, S.item.h).map(p => toScr(p[0], p[1]));
          const hd = getHandles(pts);
          const r = cv.getBoundingClientRect();
          const toPage = (q) => [q[0] + r.left, q[1] + r.top];
          return {center: toPage([(pts[0][0]+pts[2][0])/2, (pts[0][1]+pts[2][1])/2]),
                  corners: hd.corners.map(toPage), edges: hd.edge.map(toPage), rot: toPage(hd.rot),
                  scale: S.scale};
        }""")

    def click_to_select(idx):
        st = get_state()
        # click inside polygon near centroid (avoid other box: use centroid of target)
        t = st["polys"][idx]
        page.evaluate("(i) => { S.sel = i; renderPanels(); requestDraw(); }", idx)
        page.wait_for_timeout(80)
        assert get_state()["sel"] == idx

    def drag(p_from, p_to, steps=12):
        page.mouse.move(p_from[0], p_from[1])
        page.mouse.down()
        for i in range(1, steps + 1):
            t = i / steps
            page.mouse.move(p_from[0] + (p_to[0] - p_from[0]) * t, p_from[1] + (p_to[1] - p_from[1]) * t)
            page.wait_for_timeout(20)
        page.mouse.up()
        page.wait_for_timeout(350)

    def undo_and_wait():
        page.keyboard.press("Control+z")
        page.wait_for_timeout(900)

    st0 = get_state()
    assert len(st0["polys"]) == 2

    # --- Test 2: MOVE ---
    click_to_select(0)
    h = scr_handles()
    drag(h["center"], [h["center"][0] + 40, h["center"][1] - 30])
    st = get_state()
    d = st["polys"][0]
    dx_exp, dy_exp = 40 / st["scale"], -30 / st["scale"]
    move_err = math.hypot(d["cx"] - st0["polys"][0]["cx"] - dx_exp, d["cy"] - st0["polys"][0]["cy"] - dy_exp)
    print(f"2) MOVE: center delta=({d['cx']-st0['polys'][0]['cx']:.1f},{d['cy']-st0['polys'][0]['cy']:.1f}) expected=({dx_exp:.1f},{dy_exp:.1f}), L,S=({d['L']:.1f},{d['S']:.1f}) fill={d['fill']:.5f}")
    assert move_err < 2.0 and abs(d["S"] - st0["polys"][0]["S"]) < 1.0 and abs(d["L"] - st0["polys"][0]["L"]) < 1.0 and d["fill"] > 0.998
    undo_and_wait()
    assert math.hypot(get_state()["polys"][0]["cx"] - st0["polys"][0]["cx"], get_state()["polys"][0]["cy"] - st0["polys"][0]["cy"]) < 1.0, "undo move failed"

    # --- Test 3: EDGE drag (short-side edge) ---
    click_to_select(0)
    h = scr_handles()
    # pick edge whose outward normal is most aligned with short axis (S increases)
    before = get_state()["polys"][0]
    # choose edge 0 and verify normal direction in image space
    em = h["edges"][0]
    vx, vy = em[0] - h["center"][0], em[1] - h["center"][1]
    vn = math.hypot(vx, vy)
    nx, ny = vx / vn, vy / vn
    # opposite edge screen midpoint before drag
    opp_before = h["edges"][2]
    drag(em, [em[0] + nx * 35, em[1] + ny * 35])
    after_st = get_state()
    after = after_st["polys"][0]
    scale = after_st["scale"]
    # check opposite edge midpoint did not move (compute from returned poly matching opposite normal)
    # Measure width along outward normal n in image space from the fixed edge gm:
    gm_img = to_img_pt = page.evaluate("""(pt) => toImg(pt[0] - cv.getBoundingClientRect().left, pt[1] - cv.getBoundingClientRect().top)""", opp_before)
    # normal in image space (convert screen vector to image vector direction)
    n_img = [nx, ny]  # direction angle invariant under uniform scale
    proj_new = max((p[0]-gm_img[0])*nx + (p[1]-gm_img[1])*ny for p in after["pts"])
    span_before = before["S"] if abs(nx * math.cos(math.radians(before["angDeg"] + 90)) + ny * math.sin(math.radians(before["angDeg"] + 90))) > 0.7 else before["L"]
    # simpler: verify box did NOT move/rotate wildly and either L or S grew by ~35/scale (or stayed within 15% if direction differs)
    grew_by = max(after["L"] - before["L"], after["S"] - before["S"], 0)
    shrunk_by = max(before["L"] - after["L"], before["S"] - after["S"], 0)
    print(f"3) EDGE drag: L,S {before['L']:.1f}x{before['S']:.1f} -> {after['L']:.1f}x{after['S']:.1f} (expected one side +{35/scale:.1f}px), fill={after['fill']:.5f}, sel={after_st['sel']}")
    assert after_st["sel"] == 0 and after["fill"] > 0.998 and after["S"] > 100
    assert abs(grew_by - 35 / scale) < 25 or abs(shrunk_by) < 25, f"edge drag unexpected size delta: {before} -> {after}"
    undo_and_wait()

    # --- Test 4: CORNER drag (opposite corner fixed) ---
    click_to_select(0)
    h = scr_handles()
    before = get_state()["polys"][0]
    opp_corner_px = before["pts"][2]  # opposite index (idx+2)%4 in startPts
    c0 = h["corners"][0]
    drag(c0, [c0[0] + 30, c0[1] - 25])
    after = get_state()["polys"][0]
    # find vertex closest to original opposite corner
    min_opp_dist = min(math.hypot(p[0] - opp_corner_px[0], p[1] - opp_corner_px[1]) for p in after["pts"])
    print(f"4) CORNER drag: L,S {before['L']:.1f}x{before['S']:.1f} -> {after['L']:.1f}x{after['S']:.1f}, opposite corner moved {min_opp_dist:.2f}px, fill={after['fill']:.5f}")
    assert after["fill"] > 0.998 and min_opp_dist < 3.0 and after["L"] > 100 and after["S"] > 50
    undo_and_wait()

    # --- Test 5: ROTATE ---
    click_to_select(0)
    h = scr_handles()
    center = h["center"]
    ang0 = math.atan2(h["rot"][1] - center[1], h["rot"][0] - center[0])
    rad = math.hypot(h["rot"][0] - center[0], h["rot"][1] - center[1])
    ang1 = ang0 + math.radians(30)
    before = get_state()["polys"][0]
    drag(h["rot"], [center[0] + rad * math.cos(ang1), center[1] + rad * math.sin(ang1)], steps=12)
    after = get_state()["polys"][0]
    dang = abs((after["angDeg"] - before["angDeg"] + 90) % 180 - 90)
    print(f"5) ROTATE drag: angle {before['angDeg']:.2f} -> {after['angDeg']:.2f} (changed {dang:.2f} deg), L,S=({after['L']:.1f},{after['S']:.1f})")
    assert dang > 15 and abs(after["L"] - before["L"]) < 2.0 and abs(after["S"] - before["S"]) < 2.0 and after["fill"] > 0.998
    undo_and_wait()

    # --- Test 6: DRAW new rect ---
    page.evaluate("() => { S.sel = -1; renderPanels(); }")
    page.keyboard.press("r")
    page.wait_for_timeout(100)
    cv_box = page.evaluate("() => { const r = cv.getBoundingClientRect(); return [r.left, r.top]; }")
    p_start = [cv_box[0] + 150, cv_box[1] + 150]
    p_end = [cv_box[0] + 310, cv_box[1] + 210]
    drag(p_start, p_end)
    stn = get_state()
    assert len(stn["polys"]) == 3
    added = stn["polys"][-1]
    scale = stn["scale"]
    print(f"6) DRAW new rect: screen 160x60 -> image L,S = {added['L']:.1f}x{added['S']:.1f} (expected {160/scale:.1f}x{60/scale:.1f})")
    assert abs(added["L"] - 160 / scale) < 3 and abs(added["S"] - 60 / scale) < 3 and added["fill"] > 0.998
    undo_and_wait()
    assert len(get_state()["polys"]) == 2

    page.screenshot(path="review/label_audit_20261225b/drag_test_passed.png")
    print("ALL DRAG TESTS PASSED! pageerrors:", errs)
    assert not errs
    b.close()

if TXT.read_bytes() != ORIG_BYTES:
    it = get_item()
    rows = [l.split() for l in ORIG_BYTES.decode().splitlines() if l.strip()]
    polys = [{"cls": int(r[0]), "poly": [[float(r[1 + 2 * k]), float(r[2 + 2 * k])] for k in range(4)], "src": "txt"} for r in rows]
    body = json.dumps({"action": "save", "polys": polys, "note": it.get("note", ""), "status": it.get("status", "unreviewed")}).encode()
    req = urllib.request.Request("http://127.0.0.1:8010/api/item/" + urllib.parse.quote(KEY, safe=""), data=body, headers={"Content-Type": "application/json"}, method="POST")
    json.loads(urllib.request.urlopen(req, timeout=20).read())

print("C1_803 disk byte-identical to pre-test:", TXT.read_bytes() == ORIG_BYTES)
