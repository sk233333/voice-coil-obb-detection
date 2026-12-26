/* 音圈 OBB 标注器前端（AnyLabeling 风格画布交互 + 防错联动） */
'use strict';

const CLS = [
  {id: 0, name: 'Normal_Coil', short: '正常', official: '完整产品无缺陷', color: '#d4d8dd',
   rule: '官方视频实测框约 1620~1730×1607~1683px：包住线圈环和左右两焊盘（两焊盘覆盖100%），不顶满全图宽（不要2500满宽，否则与官方框IoU仅约0.5）；必须单独存在，不能与任何缺陷框同图。焊盘外侧边缘贴边走、不在焊盘里面的细引线不影响使用，按本类正常标注（如C1_3508）。'},
  {id: 1, name: 'Coil_displacement', short: '位移', official: '主线圈位置偏移', color: '#e879f9',
   rule: '框住偏移/放错位置后的主线圈本体（官方实测约 1232×1234px）；穿过的细杂铜线另按 2/3/4 类单画框（线从 1 类框内穿过属正常）；与 5 类互斥。'},
  {id: 2, name: 'Left_Pad_Stray_Copper', short: '左焊盘', official: '左焊盘存在杂乱或超长铜线', color: '#38bdf8',
   rule: '以左焊盘为基点（问题在盘内就只框盘内缺陷段，约539×178；向外伸线则含盘局部+伸出铜线到端点/画边）。不必也不应外扩包全整片焊盘：官方焊盘覆盖19%~92%均可，短边S约88~180px（22~46px@640），长L约520~954px。穿过主线圈的长铜线另用4类窄框，框间不交叉。边界：焊盘外侧边缘贴边走、不在焊盘里面的细引线/边线不影响使用，按正常0类算（如C1_3508），不要标2/3；但从焊盘向外悬空拉出的游离长铜线仍算2/3（参考官方C1_31）。'},
  {id: 3, name: 'Right_Pad_Stray_Copper', short: '右焊盘', official: '右焊盘存在杂乱或超长铜线', color: '#fb923c',
   rule: '以右焊盘为基点（向外伸线时含盘局部+伸出铜线到端点/画边，角度与线/焊盘对齐）。不强求包全整片焊盘（官方焊盘覆盖19%~92%均可），短边约88~180px（22~46px@640），长约520~954px。跨主线圈长铜线另用4类窄框，框间不交叉。边界：焊盘外侧边缘贴边走、不在焊盘里面的细引线/边线不影响使用，按正常0类算（如C1_3508），不要标3；但从焊盘向外悬空拉出的游离长铜线仍算3（参考官方C1_31）。'},
  {id: 4, name: 'Coil_Stray_Copper', short: '线圈铜', official: '主线圈存在杂铜', color: '#4ade80',
   rule: '主线圈上的杂散铜线只贴线窄框：官方实测短边约90~200px（23~51px@640）；尽量不进入焊盘区域、不与2/3框重叠交叉；一根连续铜线一个框（明显断开才拆）。缺圈图上当时误写straycopper的大方框实为5类missing。'},
  {id: 5, name: 'Coil_missing', short: '缺圈', official: '线圈缺失', color: '#facc15',
   rule: '原位缺主线圈：拉覆盖整个线圈所在环的大框，官方实测约 1496×1468px（不要只框1170×1130偏小，也不能框整张图）；可与 2/3/4 类并存，绝不与 1 类或 0 类同图。'},
];

const $ = (id) => document.getElementById(id);
const cv = $('cv');
const ctx = cv.getContext('2d');
let dpr = window.devicePixelRatio || 1;
let rafPending = false;

const S = {
  summary: null, order: [], briefs: {},
  curId: null, item: null, sel: -1,
  curCls: 2, tool: 'edit', spaceDown: false,
  scale: 0.5, tx: 0, ty: 0, autoFit: true,
  img: null, copperImg: null, copperFor: null, rawImg: null,
  showPads: true, showCopper: false, showFill: true, showLabel: true, crosshair: true, rawMode: false,
  bright: 100, contrast: 100,
  undo: [], redo: [],
  clipboard: null,
  drawing: null, drag: null,
  mouseImg: [0, 0], mouseScr: [0, 0], mouseIn: false,
  localRev: 0, savedRev: 0, saveTimer: null, saving: false,
  filter: 'all', query: '',
  lastHardSig: '',
};

/* ---------------- 几何工具 ---------------- */
function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
function deepCopy(o) { return JSON.parse(JSON.stringify(o)); }
function cross(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }
function segCross(p1, p2, q1, q2) {
  const d1 = cross(p1, p2, q1), d2 = cross(p1, p2, q2);
  const d3 = cross(q1, q2, p1), d4 = cross(q1, q2, p2);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}
function selfIntersect(p) { return p.length === 4 && (segCross(p[0], p[1], p[2], p[3]) || segCross(p[1], p[2], p[3], p[0])); }
function isConvex(p) {
  if (p.length !== 4) return false;
  const s = [];
  for (let i = 0; i < 4; i++) {
    const c = cross(p[i], p[(i + 1) % 4], p[(i + 2) % 4]);
    if (Math.abs(c) < 1e-8) return false;
    s.push(c > 0);
  }
  return s.every(Boolean) || s.every((v) => !v);
}
function orderByAngle(pts) {
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  return pts.slice().sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
}
function areaShoelace(p) {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += p[i][0] * p[(i + 1) % p.length][1] - p[(i + 1) % p.length][0] * p[i][1];
  return Math.abs(s) / 2;
}
function ptInPoly(x, y, p) {
  let sign = 0;
  for (let i = 0; i < p.length; i++) {
    const c = cross(p[i], p[(i + 1) % p.length], [x, y]);
    if (Math.abs(c) < 1e-6) continue;
    if (sign === 0) sign = c > 0 ? 1 : -1;
    else if ((c > 0 ? 1 : -1) !== sign) return false;
  }
  return true;
}
function distToSeg(px, py, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-9) return Math.hypot(px - a[0], py - a[1]);
  const t = clamp(((px - a[0]) * dx + (py - a[1]) * dy) / l2, 0, 1);
  return Math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy));
}
function convexHull(pts) {
  const p = pts.slice().sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  const build = (arr) => {
    const h = [];
    for (const q of arr) {
      while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], q) <= 0) h.pop();
      h.push(q);
    }
    return h;
  };
  return build(p).slice(0, -1).concat(build(p.slice().reverse()).slice(0, -1));
}
function minAreaRectDims(pts) {
  const h = convexHull(pts);
  let best = null;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    if (Math.hypot(dx, dy) < 1e-6) continue;
    const ang = Math.atan2(dy, dx), c = Math.cos(ang), s = Math.sin(ang);
    let umin = Infinity, umax = -Infinity, vmin = Infinity, vmax = -Infinity;
    for (const p of h) {
      const u = p[0] * c + p[1] * s, v = -p[0] * s + p[1] * c;
      if (u < umin) umin = u; if (u > umax) umax = u;
      if (v < vmin) vmin = v; if (v > vmax) vmax = v;
    }
    const w = umax - umin, hh = vmax - vmin, ar = w * hh;
    if (!best || ar < best.area - 1e-4) best = {area: ar, ang, umin, umax, vmin, vmax, c, s, w, h: hh};
  }
  if (!best) return {cx: pts[0][0], cy: pts[0][1], long: 10, short: 10, angDeg: 0};
  const uc = (best.umin + best.umax) / 2, vc = (best.vmin + best.vmax) / 2;
  const cx = uc * best.c - vc * best.s, cy = uc * best.s + vc * best.c;
  let L = best.w, S = best.h, a = best.ang;
  if (S > L) { const t = L; L = S; S = t; a += Math.PI / 2; }
  let deg = (a * 180 / Math.PI) % 180; if (deg < 0) deg += 180;
  return {cx, cy, long: L, short: S, angDeg: deg};
}
function rectFromDims(cx, cy, L, W, angDeg) {
  const a = angDeg * Math.PI / 180, ux = Math.cos(a), uy = Math.sin(a), vx = -uy, vy = ux;
  const hl = L / 2, hw = W / 2;
  return [
    [cx - hl * ux - hw * vx, cy - hl * uy - hw * vy],
    [cx + hl * ux - hw * vx, cy + hl * uy - hw * vy],
    [cx + hl * ux + hw * vx, cy + hl * uy + hw * vy],
    [cx - hl * ux + hw * vx, cy - hl * uy + hw * vy],
  ];
}
function toPxPoly(normPoly, w, h) { return normPoly.map((q) => [q[0] * w, q[1] * h]); }
function fromPxPoly(pxPoly, w, h) {
  return pxPoly.map((q) => [Math.round(clamp(q[0] / w, 0, 1) * 1e6) / 1e6, Math.round(clamp(q[1] / h, 0, 1) * 1e6) / 1e6]);
}
function minAreaRectJS(pts) {
  // 枚举 4 点凸包各边方向，取面积最小外接矩形（数学上等价 cv2.minAreaRect）
  let best = null;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    if (Math.hypot(ex, ey) < 1e-9) continue;
    const ux = ex / Math.hypot(ex, ey), uy = ey / Math.hypot(ex, ey);
    const vx = -uy, vy = ux;
    let puMin = 1e18, puMax = -1e18, pvMin = 1e18, pvMax = -1e18;
    for (const p of pts) {
      const pu = p[0] * ux + p[1] * uy, pv = p[0] * vx + p[1] * vy;
      puMin = Math.min(puMin, pu); puMax = Math.max(puMax, pu);
      pvMin = Math.min(pvMin, pv); pvMax = Math.max(pvMax, pv);
    }
    const area = (puMax - puMin) * (pvMax - pvMin);
    if (!best || area < best.area) {
      const uc = (puMin + puMax) / 2, vc = (pvMin + pvMax) / 2;
      const du = (puMax - puMin) / 2, dv = (pvMax - pvMin) / 2;
      const quad = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([su, sv]) => [
        (uc + su * du) * ux + (vc + sv * dv) * vx,
        (uc + su * du) * uy + (vc + sv * dv) * vy,
      ]);
      // u 统一取长轴方向
      if (2 * du >= 2 * dv) best = {area, quad, ux, uy, vx, vy, L: 2 * du, S: 2 * dv};
      else best = {area, quad, ux: vx, uy: vy, vx: -ux, vy: -uy, L: 2 * dv, S: 2 * du};
    }
  }
  return best;
}

function cleanLocalQuad(ptsPx, w, h) {
  if (!ptsPx || ptsPx.length !== 4) return null;
  const raw = ptsPx.map((q) => [clamp(q[0], 0, w), clamp(q[1], 0, h)]);
  if (areaShoelace(raw) < 400) return null;
  // 取最小外接旋转矩形；若超出画幅仅做整体等比收缩+平移推回，绝不逐点切角，保持矩形与长宽比
  const m = minAreaRectJS(raw);
  if (!m || !isFinite(m.L) || !isFinite(m.S) || m.L <= 0 || m.S <= 0) return null;
  const u = [m.ux, m.uy], v = [m.vx, m.vy];
  const L = m.L, S = m.S;
  const c0 = [m.quad.reduce((s, p) => s + p[0], 0) / 4, m.quad.reduce((s, p) => s + p[1], 0) / 4];
  function corners(t) {
    const hl = (L / 2) * t, hs = (S / 2) * t;
    return [[-1,-1],[1,-1],[1,1],[-1,1]].map(([sa, sb]) => [
      c0[0] + sa * hl * u[0] + sb * hs * v[0],
      c0[1] + sa * hl * u[1] + sb * hs * v[1],
    ]);
  }
  function spans(t) {
    const q = corners(t);
    const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
    return [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
  }
  function pushIn(t) {
    const q = corners(t);
    const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
    const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys);
    let dx = 0, dy = 0;
    if (xmin < 0) dx = -xmin;
    if (xmax + dx > w) dx = w - xmax;
    if (ymin < 0) dy = -ymin;
    if (ymax + dy > h) dy = h - ymax;
    // 整体平移 dx,dy 后四角已在画面内（不做逐点 clamp 以免破坏矩形形状）
    const p = orderByAngle(q.map((pt) => [pt[0] + dx, pt[1] + dy]));
    return fromPxPoly(p, w, h);
  }
  const [sx0, sy0] = spans(1);
  if (sx0 <= w && sy0 <= h) return pushIn(1);
  let lo = 0.001, hi = 1;
  for (let k = 0; k < 40; k++) { const mid = (lo + hi) / 2; const [sx, sy] = spans(mid); if (sx <= w && sy <= h) lo = mid; else hi = mid; }
  return pushIn(lo);
}

/* ---------------- 坐标变换 ---------------- */
function toImg(sx, sy) { return [(sx - S.tx) / S.scale, (sy - S.ty) / S.scale]; }
function toScr(ix, iy) { return [ix * S.scale + S.tx, iy * S.scale + S.ty]; }

function fitView() {
  if (!S.item) return;
  const cw = cv.clientWidth, ch = cv.clientHeight;
  if (cw < 40 || ch < 40) return; // 面板拖动/隐藏瞬间尺寸为0时保持原视图，避免scale触底
  S.autoFit = true;
  const pad = 20;
  S.scale = Math.min((cw - pad * 2) / S.item.w, (ch - pad * 2) / S.item.h);
  S.scale = Math.max(S.scale, 0.02);
  S.tx = (cw - S.item.w * S.scale) / 2;
  S.ty = (ch - S.item.h * S.scale) / 2;
  updateZoomLabel();
  requestDraw();
}
function zoomAt(sx, sy, factor) {
  S.autoFit = false;
  const [ix, iy] = toImg(sx, sy);
  const ns = clamp(S.scale * factor, 0.04, 20);
  S.scale = ns;
  S.tx = sx - ix * ns;
  S.ty = sy - iy * ns;
  updateZoomLabel();
  requestDraw();
}
function updateZoomLabel() { $('zoom-label').textContent = `${Math.round(S.scale * 100)}%`; }

/* ---------------- 历史（撤销/重做） ---------------- */
function snapshot() {
  if (!S.item) return;
  S.undo.push({polys: deepCopy(S.item.polys), sel: S.sel});
  if (S.undo.length > 80) S.undo.shift();
  S.redo.length = 0;
}
function doUndo() {
  if (!S.item || !S.undo.length) return;
  S.redo.push({polys: deepCopy(S.item.polys), sel: S.sel});
  const st = S.undo.pop();
  S.item.polys = st.polys;
  S.sel = st.sel < S.item.polys.length ? st.sel : S.item.polys.length - 1;
  markDirty(120);
  renderPanels(); requestDraw();
}
function doRedo() {
  if (!S.item || !S.redo.length) return;
  S.undo.push({polys: deepCopy(S.item.polys), sel: S.sel});
  const st = S.redo.pop();
  S.item.polys = st.polys;
  S.sel = st.sel < S.item.polys.length ? st.sel : -1;
  markDirty(120);
  renderPanels(); requestDraw();
}

/* ---------------- 保存（自动保存 + 硬错误拦截处理） ---------------- */
function setSaveState(kind, text) {
  const el = $('save-status');
  el.className = 'save-status ' + kind;
  el.textContent = text;
}
function markDirty(delay = 350) {
  S.localRev++;
  setSaveState('dirty', '● 编辑中…');
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(() => saveNow('save'), delay);
  updateStatusBar();
}

async function saveNow(action = 'save') {
  if (!S.item) return null;
  if (S.saveTimer) { clearTimeout(S.saveTimer); S.saveTimer = null; }
  const targetId = S.item.id;
  const sentRev = S.localRev;
  const body = {action, polys: S.item.polys, note: $('note-input').value};
  if (action === 'save') body.status = S.item.status;
  setSaveState('dirty', '保存中');
  try {
    const r = await fetch('/api/item/' + encodeURIComponent(targetId), {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!data.ok) {
      setSaveState('err', '保存失败：' + (data.error || ''));
      toast(data.error || '保存失败', 'err');
      return data;
    }
    // 更新侧栏与统计（即使已经切到别的图也更新列表）
    if (data.brief) S.briefs[targetId] = data.brief;
    if (data.summary) { S.summary = data.summary; updateStats(); }
    updateRowDOM(targetId);

    if (S.curId === targetId) {
      S.item.status = data.item.status;
      S.item.label_written = data.item.label_written;
      if (sentRev === S.localRev) {
        S.item.polys = data.item.polys;
        S.item.metrics = data.item.metrics;
        S.item.warnings = data.item.warnings;
        S.item.hard_errors = data.item.hard_errors;
        S.savedRev = sentRev;
      }
      if (!data.label_written) {
        setSaveState('err', '⚠ 未写入(有冲突)');
        const sig = (data.item.hard_errors || []).join('|');
        if (sig && sig !== S.lastHardSig) {
          toast('草稿已保留，但因规则冲突未写入正式标签：' + sig, 'err', 6500);
          S.lastHardSig = sig;
        }
      } else {
        S.lastHardSig = '';
        setSaveState('ok', `✔ 已保存 ${new Date().toLocaleTimeString().slice(0, -3)}`);
      }
      renderPanels(); requestDraw();
    }
    return data;
  } catch (e) {
    setSaveState('err', '网络/服务异常，未保存');
    toast('保存请求异常：' + e.message, 'err');
    return null;
  }
}

/* ---------------- 图片加载与翻页 ---------------- */
function loadImage() {
  if (!S.item) return;
  const id = S.item.id, raw = S.rawMode;
  const im = new Image();
  im.onload = () => {
    if (S.curId !== id || S.rawMode !== raw) return;
    S.img = im;
    requestDraw();
  };
  im.src = (raw ? '/raw/' : '/preview/') + encodeURIComponent(id);
  if (S.showCopper) loadCopper();
}
function loadCopper() {
  if (!S.item) return;
  const id = S.item.id;
  if (S.copperImg && S.copperFor === id) { requestDraw(); return; }
  const ci = new Image();
  ci.onload = () => {
    if (S.curId !== id || !S.showCopper) return;
    S.copperImg = ci; S.copperFor = id;
    requestDraw();
  };
  ci.src = '/copper/' + encodeURIComponent(id);
}

async function openItem(key) {
  if (!key) return;
  if (S.drawing) { S.drawing = null; updateDrawHint(); }
  clearTimeout(S.saveTimer); S.saveTimer = null;
  // 切换前把当前未保存改动落盘（硬错误也会存草稿到服务端 state，不丢手画）
  if (S.item && S.localRev !== S.savedRev) await saveNow('save');

  let data;
  try {
    const r = await fetch('/api/item/' + encodeURIComponent(key));
    if (!r.ok) { toast('加载图片失败：' + key, 'err'); return; }
    data = await r.json();
  } catch (e) { toast('网络错误：' + e.message, 'err'); return; }

  S.curId = key; S.item = data; S.sel = -1;
  S.undo = []; S.redo = [];
  S.localRev = 0; S.savedRev = 0; S.lastHardSig = '';
  S.img = null;
  $('note-input').value = data.note || '';
  const idx = S.order.indexOf(key) + 1;
  $('file-info').textContent = `${data.file}  [${idx}/${S.order.length}]${data.in_211 ? ' ·211' : ''}`;
  setSaveState('ok', data.label_written ? '✔ 标签已就绪（改动自动保存）' : '⚠ 当前为草稿，未写入标签');
  loadImage();
  fitView();
  renderPanels(); renderSidebarActive(); renderSidebarList();
  requestDraw();
  history.replaceState(null, '', '#' + encodeURIComponent(key));
}

function visibleOrder() {
  const f = S.filter, q = S.query.trim();
  return S.order.filter((k) => {
    const b = S.briefs[k];
    return b ? briefMatchesFilter(b, f, q) : false;
  });
}

function briefMatchesFilter(b, f, q) {
  if (q) {
    const num = (b.file.match(/C1_(\d+)/) || [])[1] || '';
    if (!(b.file.includes(q) || num.includes(q))) return false;
  }
  switch (f) {
    case 'unreviewed': return b.status === 'unreviewed';
    case 'accepted': return b.status === 'accepted';
    case 'flagged': return b.status === 'flagged';
    case 'warn': return b.warn > 0;
    case 'risk_wide': return (b.warn_codes || []).includes('WIDE_BOX');
    case 'risk_wide130': return (b.warn_codes || []).includes('WIDE_BOX') && b.max_short640 > 90;
    case 'risk_overlap':
    case 'risk_pad_miss': return (b.warn_codes || []).includes('OVERLAP_BOX');
    case 'risk_tpl_size': return (b.warn_codes || []).some((c) => c === 'NORMAL_SIZE' || c === 'MISS_SIZE');
    case 'batch_05': return !!b.batch05;
    case 'risk_long_pad': return (b.warn_codes || []).includes('LONG_PAD');
    case 'risk_pad4': return (b.warn_codes || []).includes('CLS4_PAD');
    case 'risk_split': return (b.warn_codes || []).includes('SPLIT_LINE');
    case 'hard': return b.hard > 0 || !b.label_written;
    case 'cls0': return b.classes.includes(0);
    case 'cls1': return b.classes.includes(1);
    case 'cls2': return b.classes.includes(2);
    case 'cls3': return b.classes.includes(3);
    case 'cls4': return b.classes.includes(4);
    case 'cls5': return b.classes.includes(5);
    case 'train211': return b.in_211;
    default: return true;
  }
}

async function navImage(dir) {
  if (!S.order.length) return;
  const vis = visibleOrder();
  if (!vis.length) { toast('当前筛选条件下没有图片', 'warn'); return; }
  const idx = vis.indexOf(S.curId);
  let nxt;
  if (idx < 0) nxt = vis[0];
  else nxt = vis[clamp(idx + dir, 0, vis.length - 1)];
  if (nxt === S.curId && idx === clamp(idx + dir, 0, vis.length - 1)) {
    toast(dir > 0 ? '已到当前筛选范围最后一张' : '已到当前筛选范围第一张', 'info', 1500);
    return;
  }
  await openItem(nxt);
}

async function acceptNext() {
  const data = await saveNow('accept');
  if (!data || !data.ok) return;
  if (!data.label_written) {
    toast('存在 1+5 共存或 0 类混框等硬冲突，标签未写入；请先修改（或按 X 标为待确认跳过）', 'err', 5000);
    return;
  }
  await navImage(1);
}
async function flagNext() {
  await saveNow('flag');
  await navImage(1);
}

/* ---------------- 侧栏与面板渲染 ---------------- */
function updateStats() {
  if (!S.summary) return;
  const sc = S.summary.status_counts;
  $('st-acc').textContent = sc.accepted || 0;
  $('st-sub').textContent = `待确认 ${sc.flagged || 0} · 未复核 ${sc.unreviewed || 0}`;
  $('prog-fill').style.width = `${(sc.accepted || 0) / Math.max(S.summary.total, 1) * 100}%`;
  $('st-warn').textContent = `${S.summary.n_warn_images || 0} 图有提示`;
  $('st-hard').textContent = `${S.summary.n_hard_images || 0} 图被拦截`;
}

function buildSidebarDOM() {
  const box = $('item-list');
  box.innerHTML = '';
  for (const k of S.order) {
    const row = document.createElement('div');
    row.className = 'item-row';
    row.id = 'row-' + CSS.escape(k);
    row.dataset.key = k;
    row.addEventListener('click', () => openItem(k));
    box.appendChild(row);
    updateRowDOM(k);
  }
}

function updateRowDOM(k) {
  const row = $('row-' + CSS.escape(k));
  const b = S.briefs[k];
  if (!row || !b) return;
  const shortName = b.file.replace('.bmp.bmp', '');
  const colorOrder = [4, 1, 2, 3, 5, 0].filter((c) => b.classes.includes(c));
  const minis = colorOrder.map((c) => `<span class="cls-mini" style="background:${CLS[c].color}" title="${c}类"></span>`).join('');
  const wBadge = b.hard || !b.label_written ? `<span class="badge-hard" title="存在规则冲突，新标签未写入">!</span>` :
    (b.warn > 0 ? `<span class="badge-warn" title="${b.warn} 条质检提示">⚠${b.warn}</span>` : '');
  const tag211 = b.in_211 ? `<span class="badge-211" title="在当前 211 精选训练清单内">211</span>` : '';
  row.innerHTML = `<span class="dot ${b.status}"></span>
    <span class="split-tag ${b.split === 'train' ? 'tr' : ''}">${b.split === 'train' ? 'T' : 'V'}</span>
    <span class="item-name" title="${b.file}">${shortName}</span>
    ${minis}${tag211}
    <span class="row-badges">${wBadge}</span>`;
  row.title = `${b.file}\n状态：${b.status === 'accepted' ? '已复核' : b.status === 'flagged' ? '待确认' : '未复核'}，框数 ${b.n}`;
}

function renderSidebarActive() {
  document.querySelectorAll('.item-row.active').forEach((el) => el.classList.remove('active'));
  if (!S.curId) return;
  const row = $('row-' + CSS.escape(S.curId));
  if (row) {
    row.classList.add('active');
    if (row.style.display !== 'none') {
      // 只滚动左侧列表自身，绝不用 scrollIntoView（它会连带滚动外层容器导致整页偏移）
      const list = $('item-list');
      if (list) {
        const rr = row.getBoundingClientRect(), lr = list.getBoundingClientRect();
        if (rr.top < lr.top) list.scrollTop += (rr.top - lr.top);
        else if (rr.bottom > lr.bottom) list.scrollTop += (rr.bottom - lr.bottom);
      }
    }
  }
}
function renderSidebarList() {
  const f = S.filter;
  document.querySelectorAll('.item-row').forEach((row) => {
    const k = row.dataset.key, b = S.briefs[k];
    if (!b) return;
    row.style.display = briefMatchesFilter(b, f, S.query.trim()) ? '' : 'none';
  });
  renderSidebarActive();
}

function renderClassButtons() {
  const box = $('cls-buttons');
  box.innerHTML = '';
  for (const c of CLS) {
    const b = document.createElement('button');
    const isActive = S.sel >= 0 && S.item && S.item.polys[S.sel] && S.item.polys[S.sel].cls === c.id;
    b.className = 'cls-btn' + (isActive || (S.sel < 0 && S.curCls === c.id) ? ' active-default' : '');
    b.title = `${c.id} ${c.name}\n官方含义：${c.official}\n${c.rule}`;
    b.innerHTML = `<span class="cls-swatch" style="background:${c.color};border:1px solid rgba(0,0,0,.15)"></span><span>${c.id} ${c.short}</span><span class="cls-key">${c.id}</span>`;
    b.addEventListener('click', () => setClassOfSelectedOrDefault(c.id));
    box.appendChild(b);
  }
  const activeCls = (S.sel >= 0 && S.item && S.item.polys[S.sel]) ? S.item.polys[S.sel].cls : S.curCls;
  const ac = CLS[activeCls];
  $('cls-rule').textContent = `【${ac.id} ${ac.name}】${ac.official}\n${ac.rule}`;
}

function setClassOfSelectedOrDefault(cid) {
  if (S.sel >= 0 && S.item && S.item.polys[S.sel]) {
    snapshot();
    S.item.polys[S.sel].cls = cid;
    S.item.polys[S.sel].src = 'manual_cls';
    S.curCls = cid;
    markDirty(150);
    renderPanels(); requestDraw();
    toast(`框 #${S.sel + 1} 已改为 ${cid} 类（${CLS[cid].short}）`, 'info', 1300);
  } else {
    S.curCls = cid;
    renderClassButtons();
  }
}

function renderShapeList() {
  const box = $('shape-list');
  box.innerHTML = '';
  if (!S.item) { $('shape-count').textContent = ''; return; }
  const ps = S.item.polys || [];
  $('shape-count').textContent = `(${ps.length})`;
  const warnIdx = new Set((S.item.warnings || []).map((w) => w.idx));
  ps.forEach((b, i) => {
    const row = document.createElement('div');
    row.className = 'shape-row' + (i === S.sel ? ' active' : '');
    const pts = toPxPoly(b.poly, S.item.w, S.item.h);
    const r = minAreaRectDims(pts);
    const m = (S.item.metrics || [])[i];
    const s640 = m ? m.short640 : r.short * 640 / S.item.w;
    let extra = `短边${s640.toFixed(0)}@640`;
    if (b.cls === 2 || b.cls === 3) {
      const cov = b.cls === 2 ? (m ? m.padL_cover : 1) : (m ? m.padR_cover : 1);
      extra += ` · 盘${(cov * 100).toFixed(0)}%`;
    }
    const selOpts = CLS.map((c) => `<option value="${c.id}" ${c.id === b.cls ? 'selected' : ''}>${c.id} ${c.short}</option>`).join('');
    row.innerHTML = `
      <div class="shape-top">
        <span class="shape-idx">#${i + 1}</span>
        <span class="cls-swatch" style="background:${CLS[b.cls].color}"></span>
        <select class="cls-select" title="改此类别">${selOpts}</select>
        ${warnIdx.has(i) ? '<span class="badge-warn">⚠</span>' : ''}
        <button class="del-mini" title="删除此框">✕</button>
      </div>
      <div class="shape-sub"><span>长${Math.round(r.long)} × 宽${Math.round(r.short)}px</span><span>${extra}</span></div>`;
    row.addEventListener('click', (e) => {
      if (e.target.closest('select') || e.target.closest('button')) return;
      S.sel = i; renderPanels(); requestDraw();
    });
    row.querySelector('select').addEventListener('change', (e) => {
      snapshot();
      b.cls = parseInt(e.target.value, 10);
      b.src = 'manual_cls';
      S.sel = i;
      markDirty(120); renderPanels(); requestDraw();
    });
    row.querySelector('.del-mini').addEventListener('click', (e) => {
      e.stopPropagation();
      deleteBox(i);
    });
    box.appendChild(row);
  });
}

function renderQC() {
  const list = $('qc-list');
  const badge = $('qc-badge');
  list.innerHTML = '';
  if (!S.item) { badge.textContent = '0'; badge.className = 'qc-badge'; return; }
  const hard = S.item.hard_errors || [], warns = S.item.warnings || [];
  const n = hard.length + warns.length;
  badge.textContent = n;
  badge.className = 'qc-badge' + (hard.length ? ' err' : n ? ' warn' : '');
  for (const h of hard) {
    const d = document.createElement('div');
    d.className = 'qc-item err'; d.textContent = h;
    list.appendChild(d);
  }
  for (const w of warns) {
    const d = document.createElement('div');
    d.className = 'qc-item warn'; d.textContent = w.msg;
    if (w.idx != null) d.addEventListener('click', () => { S.sel = w.idx; renderPanels(); requestDraw(); });
    list.appendChild(d);
  }
  if (!n) {
    const d = document.createElement('div');
    d.className = 'qc-ok'; d.textContent = '✔ 本图未检出标签规则问题';
    list.appendChild(d);
  }
}

function renderPanels() {
  renderClassButtons();
  renderShapeList();
  renderQC();
  updateStatusBar();
}

function deleteBox(idx = S.sel) {
  if (!S.item || idx < 0 || idx >= S.item.polys.length) return;
  snapshot();
  S.item.polys.splice(idx, 1);
  S.sel = Math.min(idx, S.item.polys.length - 1);
  markDirty(180); renderPanels(); requestDraw();
}

/* ---------------- 状态栏 / 提示 ---------------- */
function toast(msg, kind = 'info', ms = 3200) {
  const box = $('toasts');
  const d = document.createElement('div');
  d.className = 'toast ' + kind;
  d.textContent = msg;
  box.appendChild(d);
  setTimeout(() => d.remove(), ms);
}
function updateDrawHint() {
  const el = $('draw-hint');
  if (S.drawing) {
    el.classList.remove('hidden');
    if (S.drawing.kind === 'rot') {
      if (S.drawing.phase === 1) el.textContent = '旋转框：移动鼠标预览长轴 → 点击第 2 点确定终点（Esc 取消）';
      else if (S.drawing.phase === 2) el.textContent = '旋转框：移动鼠标确定框的宽度（实时看宽度 px）→ 点击第 3 点完成（Esc 取消）';
    } else if (S.drawing.kind === 'poly') {
      el.textContent = `四点框：再点击 ${4 - S.drawing.pts.length} 个顶点自动完成（Backspace 撤上一点，Esc 取消）`;
    } else {
      el.textContent = '拖动绘制矩形…';
    }
  } else if (S.tool === 'rot') {
    el.classList.remove('hidden');
    el.textContent = '旋转框：直接拖拽出正框；或依次点击「起点 → 终点（定方向） → 第三下（定宽度）」。画完可 Alt+滚轮或拖圆柄旋转';
  } else if (S.tool === 'poly') {
    el.classList.remove('hidden');
    el.textContent = '四点框：依次点击 4 个顶点（贴铜线走向，自动按凸四边形排序）';
  } else if (S.tool === 'rect') {
    el.classList.remove('hidden');
    el.textContent = '正框：按住左键拖出轴对齐矩形，松开完成';
  } else {
    el.classList.add('hidden');
  }
}
function setTool(t) {
  S.tool = t;
  S.drawing = null;
  document.querySelectorAll('.tool-btn').forEach((b) => b.classList.toggle('active', b.dataset.tool === t));
  cv.style.cursor = t === 'pan' ? 'grab' : (t === 'edit' ? 'default' : 'crosshair');
  updateDrawHint(); requestDraw();
}

function updateStatusBar() {
  const parts = [`(${Math.round(S.mouseImg[0])}, ${Math.round(S.mouseImg[1])})`];
  if (S.item && S.sel >= 0 && S.item.polys[S.sel]) {
    const b = S.item.polys[S.sel];
    const pts = toPxPoly(b.poly, S.item.w, S.item.h);
    const r = minAreaRectDims(pts);
    parts.push(`#${S.sel + 1} [${b.cls} ${CLS[b.cls].short}] 长${r.long.toFixed(0)}×宽${r.short.toFixed(0)}px（宽${(r.short * 640 / S.item.w).toFixed(1)}@640）∠${r.angDeg.toFixed(1)}°`);
  }
  if (S.drawing && S.drawing.pts && S.drawing.pts.length >= 2) {
    const p = S.drawing.pts;
    const r = minAreaRectDims(p.length === 4 ? p : [p[0], p[p.length - 1], p[p.length - 1], p[0]]);
    parts.push(`绘制中 宽 ${r.short.toFixed(0)}px（${(r.short * 640 / S.item.w).toFixed(1)}@640）长 ${r.long.toFixed(0)}px`);
  }
  $('status-bar').textContent = parts.join(' | ');
}

/* ---------------- 画布绘制 ---------------- */
function requestDraw() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; draw(); });
}
let lastGoodW = 0, lastGoodH = 0;
function resizeCanvas() {
  const w = cv.clientWidth, h = cv.clientHeight;
  // 拖动标签页/切到后台时容器可能短暂为0或极小：不改写画布位图和视图参数，等恢复后再处理
  if (w < 40 || h < 40) { requestDraw(); return; }

  const oldDpr = dpr || window.devicePixelRatio || 1;
  const oldW = cv.width / oldDpr, oldH = cv.height / oldDpr;
  dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.round(w * dpr));
  cv.height = Math.max(1, Math.round(h * dpr));

  if (S.item) {
    const refW = oldW >= 40 ? oldW : (lastGoodW || w);
    const refH = oldH >= 40 ? oldH : (lastGoodH || h);
    // 处于适应窗口模式、或从隐藏/极小尺寸恢复、或比例异常触底时，自动重新适应画布
    if (S.autoFit || S.scale < 0.04 || oldW < 40 || oldH < 40 || lastGoodW === 0) {
      fitView();
      lastGoodW = w; lastGoodH = h;
      return;
    }
    // 手动缩放/平移状态：保持视野中心对应的图像点不动，避免拖动标签页时视角乱跳
    const icx = (refW / 2 - S.tx) / S.scale;
    const icy = (refH / 2 - S.ty) / S.scale;
    S.tx = w / 2 - icx * S.scale;
    S.ty = h / 2 - icy * S.scale;
    updateZoomLabel();
  }
  lastGoodW = w; lastGoodH = h;
  requestDraw();
}

function draw() {
  const cw = cv.clientWidth, ch = cv.clientHeight;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  ctx.fillStyle = '#202327';
  ctx.fillRect(0, 0, cw, ch);
  if (!S.item) return;
  const w = S.item.w, h = S.item.h;

  // 图像
  ctx.save();
  ctx.translate(S.tx, S.ty);
  ctx.scale(S.scale, S.scale);
  if (S.img) {
    ctx.imageSmoothingEnabled = S.scale < 1;
    ctx.imageSmoothingQuality = 'high';
    ctx.filter = (S.bright !== 100 || S.contrast !== 100) ? `brightness(${S.bright}%) contrast(${S.contrast}%)` : 'none';
    ctx.drawImage(S.img, 0, 0, w, h);
    ctx.filter = 'none';
  } else {
    ctx.fillStyle = '#2b3038';
    ctx.fillRect(0, 0, w, h);
  }

  // 铜线掩膜叠加
  if (S.showCopper && S.copperImg && S.copperFor === S.curId) {
    ctx.globalAlpha = 0.9;
    ctx.drawImage(S.copperImg, 0, 0, w, h);
    ctx.globalAlpha = 1;
  }

  // 焊盘轮廓（白虚线）
  if (S.showPads && S.item.pads) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 2 / S.scale;
    ctx.setLineDash([12 / S.scale, 8 / S.scale]);
    for (const side of ['L', 'R']) {
      const hull = S.item.pads[side];
      if (!hull || !hull.length) continue;
      ctx.beginPath();
      hull.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
      ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
    // 焊盘文字
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (const [side, lab] of [['L', '左焊盘区'], ['R', '右焊盘区']]) {
      const hull = S.item.pads[side];
      if (!hull || !hull.length) continue;
      const cx = hull.reduce((s, p) => s + p[0], 0) / hull.length * S.scale + S.tx;
      const cy = hull.reduce((s, p) => s + p[1], 0) / hull.length * S.scale + S.ty;
      ctx.font = 'bold 12px sans-serif';
      ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(15,23,42,0.85)';
      ctx.strokeText(lab, cx - 22, cy);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(lab, cx - 22, cy);
    }
    ctx.restore();
  }

  // 多边形
  const warnIdx = new Set((S.item.warnings || []).map((wd) => wd.idx));
  S.item.polys.forEach((b, i) => {
    const pts = toPxPoly(b.poly, w, h);
    ctx.beginPath();
    pts.forEach((p, j) => j ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.closePath();
    const col = CLS[b.cls].color;
    if (S.showFill) {
      ctx.fillStyle = col + (i === S.sel ? '3a' : '1f');
      ctx.fill();
    }
    ctx.strokeStyle = col;
    ctx.lineWidth = (i === S.sel ? 3 : 2) / S.scale;
    ctx.setLineDash([]);
    ctx.stroke();
    if (warnIdx.has(i)) {
      ctx.strokeStyle = 'rgba(251,146,60,0.95)';
      ctx.lineWidth = 1.6 / S.scale;
      ctx.setLineDash([8 / S.scale, 6 / S.scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  });
  ctx.restore();

  // 屏幕空间文字与手柄
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (S.showLabel) {
    S.item.polys.forEach((b, i) => {
      const pts = toPxPoly(b.poly, w, h).map((p) => toScr(p[0], p[1]));
      let mx = Infinity, my = Infinity;
      pts.forEach((p) => { if (p[1] < my) { my = p[1]; mx = p[0]; } });
      const txt = `${i + 1}:${b.cls} ${CLS[b.cls].short}`;
      ctx.font = '11px sans-serif';
      const tw = ctx.measureText(txt).width + 10;
      const lx = clamp(mx - 4, 2, Math.max(2, cw - tw - 2));
      const ly = clamp(my - 20, 2, Math.max(2, ch - 19));
      ctx.fillStyle = i === S.sel ? 'rgba(37,99,235,0.92)' : 'rgba(15,23,42,0.78)';
      ctx.fillRect(lx, ly, tw, 17);
      ctx.fillStyle = '#fff';
      ctx.fillText(txt, lx + 5, ly + 13);
    });
  }

  if (S.sel >= 0 && S.item.polys[S.sel]) {
    const b = S.item.polys[S.sel];
    const pts = toPxPoly(b.poly, w, h).map((p) => toScr(p[0], p[1]));
    const handles = getHandles(pts);
    // 旋转柄连线
    ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(handles.edge[0][0], handles.edge[0][1]); ctx.lineTo(handles.rot[0], handles.rot[1]); ctx.stroke();
    handles.corners.forEach((c, i) => {
      ctx.fillStyle = '#fff'; ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 1.5;
      ctx.fillRect(c[0] - 5, c[1] - 5, 10, 10); ctx.strokeRect(c[0] - 5, c[1] - 5, 10, 10);
      ctx.font = '10px monospace'; ctx.fillStyle = '#93c5fd'; ctx.fillText(String(i + 1), c[0] + 7, c[1] - 6);
    });
    handles.edge.forEach((e) => {
      ctx.beginPath(); ctx.arc(e[0], e[1], 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#bfdbfe'; ctx.fill(); ctx.stroke();
    });
    ctx.beginPath(); ctx.arc(handles.rot[0], handles.rot[1], 6, 0, Math.PI * 2);
    ctx.fillStyle = '#38bdf8'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.stroke();
  }

  // 绘制预览
  if (S.drawing) {
    const d = S.drawing;
    let preview = null;
    if (d.kind === 'rect' && d.cur) {
      preview = [[d.start[0], d.start[1]], [d.cur[0], d.start[1]], [d.cur[0], d.cur[1]], [d.start[0], d.cur[1]]];
    } else if (d.kind === 'rot') {
      if (d.phase === 1 && d.cur && d.p1) {
        ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
        ctx.beginPath();
        const a = toScr(d.p1[0], d.p1[1]), b = toScr(d.cur[0], d.cur[1]);
        ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
        // 画正交细参考线
      } else if (d.phase === 2 && d.p1 && d.p2 && d.cur) {
        preview = rotPreview3(d.p1, d.p2, d.cur);
      }
    } else if (d.kind === 'poly') {
      const pts = d.pts.slice();
      if (d.cur) pts.push(d.cur);
      if (pts.length >= 2) {
        ctx.strokeStyle = CLS[S.curCls].color; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
        ctx.beginPath();
        pts.forEach((p, i) => { const s = toScr(p[0], p[1]); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); });
        ctx.stroke(); ctx.setLineDash([]);
      }
      d.pts.forEach((p, i) => {
        const s = toScr(p[0], p[1]);
        ctx.fillStyle = '#fff'; ctx.strokeStyle = '#2563eb';
        ctx.beginPath(); ctx.arc(s[0], s[1], 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#fff'; ctx.font = '11px monospace'; ctx.fillText(String(i + 1), s[0] + 7, s[1] - 6);
      });
    }
    if (preview) {
      ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2; ctx.setLineDash([7, 4]);
      ctx.beginPath();
      preview.forEach((p, i) => { const s = toScr(p[0], p[1]); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); });
      ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(250,204,21,0.10)'; ctx.fill();
      const r = minAreaRectDims(preview);
      const s0 = toScr(preview[0][0], preview[0][1]);
      ctx.fillStyle = 'rgba(15,23,42,0.88)';
      ctx.fillRect(s0[0] + 8, s0[1] - 30, 230, 20);
      ctx.fillStyle = '#fde68a'; ctx.font = '11px monospace';
      ctx.fillText(`长${r.long.toFixed(0)}×宽${r.short.toFixed(0)}px 宽${(r.short * 640 / w).toFixed(1)}@640`, s0[0] + 12, s0[1] - 16);
    }
  }

  // 十字线
  if (S.crosshair && S.mouseIn && S.tool !== 'pan') {
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(0, S.mouseScr[1]); ctx.lineTo(cw, S.mouseScr[1]);
    ctx.moveTo(S.mouseScr[0], 0); ctx.lineTo(S.mouseScr[0], ch);
    ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
}

function getHandles(scrPts) {
  const corners = scrPts;
  const edge = scrPts.map((p, i) => [(p[0] + scrPts[(i + 1) % 4][0]) / 2, (p[1] + scrPts[(i + 1) % 4][1]) / 2]);
  const csx = scrPts.reduce((s, p) => s + p[0], 0) / 4, csy = scrPts.reduce((s, p) => s + p[1], 0) / 4;
  let dx = edge[0][0] - csx, dy = edge[0][1] - csy;
  const n = Math.hypot(dx, dy) || 1;
  dx /= n; dy /= n;
  const rot = [edge[0][0] + dx * 28, edge[0][1] + dy * 28];
  return {corners, edge, rot};
}

function rotPreview3(p1, p2, m) {
  const ux = p2[0] - p1[0], uy = p2[1] - p1[1];
  const L = Math.hypot(ux, uy) || 1;
  const u = [ux / L, uy / L], v = [-u[1], u[0]];
  const t = (m[0] - p1[0]) * v[0] + (m[1] - p1[1]) * v[1];
  const W = Math.max(Math.abs(t), 4);
  const sgn = t >= 0 ? 1 : -1;
  const a = p1, b = p2;
  const c = [p2[0] + sgn * W * v[0], p2[1] + sgn * W * v[1]];
  const d = [p1[0] + sgn * W * v[0], p1[1] + sgn * W * v[1]];
  return [a, b, c, d];
}

/* ---------------- 手柄 / 拾取几何 ---------------- */
function boxFrame(pts) {
  const r = minAreaRectDims(pts);
  const a = r.angDeg * Math.PI / 180;
  const u = [Math.cos(a), Math.sin(a)], v = [-u[1], u[0]];
  const c = [r.cx, r.cy];
  const signs = pts.map((p) => {
    const du = (p[0] - c[0]) * u[0] + (p[1] - c[1]) * u[1];
    const dv = (p[0] - c[0]) * v[0] + (p[1] - c[1]) * v[1];
    return [du >= 0 ? 1 : -1, dv >= 0 ? 1 : -1];
  });
  return {u, v, c, L: r.long, W: r.short, signs, angDeg: r.angDeg};
}
function rebuildFromFrame(F, c, L, W) {
  return F.signs.map((sg) => [
    c[0] + sg[0] * L / 2 * F.u[0] + sg[1] * W / 2 * F.v[0],
    c[1] + sg[0] * L / 2 * F.u[1] + sg[1] * W / 2 * F.v[1],
  ]);
}
function rotateAround(pts, center, angRad) {
  const cs = Math.cos(angRad), sn = Math.sin(angRad);
  return pts.map((p) => {
    const dx = p[0] - center[0], dy = p[1] - center[1];
    return [center[0] + dx * cs - dy * sn, center[1] + dx * sn + dy * cs];
  });
}

/* ---------------- 鼠标交互 ---------------- */
function canvasPos(e) {
  const r = cv.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

cv.addEventListener('contextmenu', (e) => e.preventDefault());

// 全局拦截浏览器级缩放（Ctrl+滚轮 / 触控板捏合 ctrlKey wheel），只拦缩放不拦普通列表滚动
window.addEventListener('wheel', (e) => {
  if (e.ctrlKey || e.metaKey) e.preventDefault();
}, {passive: false, capture: true});
window.addEventListener('gesturestart', (e) => e.preventDefault(), {passive: false});
window.addEventListener('gesturechange', (e) => e.preventDefault(), {passive: false});
// 触摸屏双指捏合直接在 touch 阶段拦截（preventDefault 对 pinch 生效），单指滚动侧栏列表不受影响
window.addEventListener('touchstart', (e) => { if (e.touches.length >= 2) e.preventDefault(); }, {passive: false, capture: true});
window.addEventListener('touchmove', (e) => { if (e.touches.length >= 2) e.preventDefault(); }, {passive: false, capture: true});

function resetAllView() {
  try { window.scrollTo(0, 0); } catch (_) {}
  document.documentElement.scrollLeft = 0; document.documentElement.scrollTop = 0;
  document.body.scrollLeft = 0; document.body.scrollTop = 0;
  document.querySelectorAll('.toolbar, .canvas-bottom-bar, .workspace').forEach((el) => { el.scrollLeft = 0; el.scrollTop = 0; });
  resizeCanvas();
  fitView();
  const s = window.visualViewport ? window.visualViewport.scale : 1;
  if (s > 1.05) {
    toast(`浏览器视野仍处于放大状态（${Math.round(s * 100)}%）。请按 Ctrl+0，或在预览页面上双指向外张开捏合手势还原，或在系统浏览器打开 http://127.0.0.1:8010 使用`, 'warn', 6000);
  } else {
    toast('已复位画面与滚动位置', 'ok', 1200);
  }
}
window.visualViewport && window.visualViewport.addEventListener('resize', () => {
  const s = window.visualViewport.scale;
  document.body.dataset.browserZoom = s > 1.05 ? String(Math.round(s * 100)) : '';
});

cv.addEventListener('wheel', (e) => {
  e.preventDefault();
  const [sx, sy] = canvasPos(e);
  if (e.altKey && S.sel >= 0 && S.item && S.item.polys[S.sel] && S.tool === 'edit') {
    const now = performance.now();
    if (!S._wheelRotLast || now - S._wheelRotLast > 700) snapshot();
    S._wheelRotLast = now;
    const dAng = (e.deltaY > 0 ? 1 : -1) * (e.shiftKey ? 5 : 0.5);
    const pts = toPxPoly(S.item.polys[S.sel].poly, S.item.w, S.item.h);
    const r = minAreaRectDims(pts);
    const np = rectFromDims(r.cx, r.cy, r.long, r.short, r.angDeg + dAng);
    const clean = cleanLocalQuad(np, S.item.w, S.item.h);
    if (clean) { S.item.polys[S.sel].poly = clean; S.item.polys[S.sel].src = 'manual_rot'; markDirty(300); renderShapeList(); }
    return;
  }
  zoomAt(sx, sy, Math.pow(1.0016, -e.deltaY));
}, {passive: false});

cv.addEventListener('mousedown', (e) => {
  if (!S.item) return;
  try { cv.focus({preventScroll: true}); } catch (_) { cv.focus(); }
  const [sx, sy] = canvasPos(e);
  const P = toImg(sx, sy);
  const w = S.item.w, h = S.item.h;

  // 右键 / 中键 / 空格 / 抓手工具 → 平移
  if (e.button === 2 || e.button === 1 || S.spaceDown || S.tool === 'pan') {
    S.drag = {type: 'pan', sx, sy, tx0: S.tx, ty0: S.ty};
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    return;
  }
  if (e.button !== 0) return;

  if (S.tool === 'edit') {
    // 选中框手柄优先
    if (S.sel >= 0 && S.item.polys[S.sel]) {
      const ptsPx = toPxPoly(S.item.polys[S.sel].poly, w, h);
      const scrPts = ptsPx.map((p) => toScr(p[0], p[1]));
      const hd = getHandles(scrPts);
      for (let i = 0; i < 4; i++) {
        if (Math.hypot(sx - hd.rot[0], sy - hd.rot[1]) < 10) {
          S.drag = {type: 'rotate', startPts: ptsPx, center: minAreaRectDims(ptsPx), p0ang: Math.atan2(P[1] - minAreaRectDims(ptsPx).cy, P[0] - minAreaRectDims(ptsPx).cx), undoPushed: false};
          try { cv.setPointerCapture(e.pointerId); } catch (_) {} return;
        }
      }
      for (let i = 0; i < 4; i++) {
        if (Math.hypot(sx - hd.corners[i][0], sy - hd.corners[i][1]) < 9) {
          S.drag = {type: 'corner', idx: i, startPts: ptsPx, frame: boxFrame(ptsPx), undoPushed: false};
          try { cv.setPointerCapture(e.pointerId); } catch (_) {} return;
        }
      }
      for (let i = 0; i < 4; i++) {
        if (Math.hypot(sx - hd.edge[i][0], sy - hd.edge[i][1]) < 8) {
          S.drag = {type: 'edge', idx: i, startPts: ptsPx, frame: boxFrame(ptsPx), undoPushed: false};
          try { cv.setPointerCapture(e.pointerId); } catch (_) {} return;
        }
      }
    }
    // 命中框：后画的在上面；重叠时优先包含点且面积较小的
    let hit = -1;
    for (let i = S.item.polys.length - 1; i >= 0; i--) {
      const pts = toPxPoly(S.item.polys[i].poly, w, h);
      if (ptInPoly(P[0], P[1], pts)) { hit = i; break; }
    }
    if (hit < 0) {
      for (let i = S.item.polys.length - 1; i >= 0; i--) {
        const pts = toPxPoly(S.item.polys[i].poly, w, h);
        for (let j = 0; j < 4; j++) {
          if (distToSeg(P[0], P[1], pts[j], pts[(j + 1) % 4]) * S.scale < 7) { hit = i; break; }
        }
        if (hit >= 0) break;
      }
    }
    if (hit >= 0) {
      S.sel = hit;
      const ptsPx = toPxPoly(S.item.polys[hit].poly, w, h);
      S.drag = {type: 'move', startImg: P, startPts: ptsPx, undoPushed: false};
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    } else {
      S.sel = -1;
      S.drag = {type: 'pan', sx, sy, tx0: S.tx, ty0: S.ty};
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    }
    renderPanels(); requestDraw();
    return;
  }

  if (S.tool === 'rect') {
    S.drawing = {kind: 'rect', start: [clamp(P[0], 0, w), clamp(P[1], 0, h)], cur: [clamp(P[0], 0, w), clamp(P[1], 0, h)]};
    S.drag = {type: 'draw', sx, sy};
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    requestDraw();
    return;
  }

  if (S.tool === 'rot') {
    if (!S.drawing || S.drawing.kind !== 'rot') S.drawing = {kind: 'rot', phase: 0, p1: null, p2: null, cur: [clamp(P[0], 0, w), clamp(P[1], 0, h)]};
    // 三个阶段都记录 press 信息；只有 phase 0 允许按住拖动直接出正框
    S.drag = {type: 'rot-drag', phaseAtDown: S.drawing.phase, sx, sy, startP: [clamp(P[0], 0, w), clamp(P[1], 0, h)], moved: false};
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    return;
  }

  if (S.tool === 'poly') {
    if (!S.drawing || S.drawing.kind !== 'poly') S.drawing = {kind: 'poly', pts: [], cur: [P[0], P[1]]};
    S.drag = {type: 'poly-click', sx, sy, p: [clamp(P[0], 0, w), clamp(P[1], 0, h)]};
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    return;
  }
});

cv.addEventListener('mousemove', (e) => {
  const [sx, sy] = canvasPos(e);
  S.mouseScr = [sx, sy]; S.mouseIn = true;
  S.mouseImg = toImg(sx, sy);
  if (S.drawing) {
    S.drawing.cur = [clamp(S.mouseImg[0], 0, S.item.w), clamp(S.mouseImg[1], 0, S.item.h)];
    updateStatusBar();
  }

  if (S.drag) {
    const d = S.drag, w = S.item.w, h = S.item.h;
    if (d.type === 'pan') {
      S.autoFit = false;
      S.tx = d.tx0 + (sx - d.sx); S.ty = d.ty0 + (sy - d.sy);
      updateZoomLabel();
    } else if (d.type === 'draw' && S.drawing) {
      S.drawing.cur = [clamp(S.mouseImg[0], 0, w), clamp(S.mouseImg[1], 0, h)];
    } else if (d.type === 'rot-drag') {
      if (d.phaseAtDown === 0) {
        if (Math.hypot(sx - d.sx, sy - d.sy) > 5) d.moved = true;
        if (d.moved) {
          S.drawing = {kind: 'rect', start: d.startP, cur: [clamp(S.mouseImg[0], 0, w), clamp(S.mouseImg[1], 0, h)]};
        } else if (S.drawing) {
          S.drawing.cur = [clamp(S.mouseImg[0], 0, w), clamp(S.mouseImg[1], 0, h)];
        }
      }
    } else if (d.type === 'move') {
      if (!d.undoPushed) { snapshot(); d.undoPushed = true; }
      const dx = S.mouseImg[0] - d.startImg[0], dy = S.mouseImg[1] - d.startImg[1];
      let np = d.startPts.map((p) => [p[0] + dx, p[1] + dy]);
      const minX = Math.min(...np.map((p) => p[0])), maxX = Math.max(...np.map((p) => p[0]));
      const minY = Math.min(...np.map((p) => p[1])), maxY = Math.max(...np.map((p) => p[1]));
      let ox = 0, oy = 0;
      if (minX < 0) ox = -minX; else if (maxX > w) ox = w - maxX;
      if (minY < 0) oy = -minY; else if (maxY > h) oy = h - maxY;
      np = np.map((p) => [p[0] + ox, p[1] + oy]);
      const clean = cleanLocalQuad(np, w, h);
      if (clean) { S.item.polys[S.sel].poly = clean; S.item.polys[S.sel].src = 'manual_move'; S.localRev++; }
    } else if (d.type === 'corner') {
      if (!d.undoPushed) { snapshot(); d.undoPushed = true; }
      const F0 = d.startPts[(d.idx + 2) % 4];
      const u = d.frame.u, v = d.frame.v, sg = d.frame.signs[d.idx];
      const a = (S.mouseImg[0] - F0[0]) * u[0] + (S.mouseImg[1] - F0[1]) * u[1];
      const b = (S.mouseImg[0] - F0[0]) * v[0] + (S.mouseImg[1] - F0[1]) * v[1];
      const L = Math.max(a * sg[0], 8), W = Math.max(b * sg[1], 8);
      const C = [F0[0] + 0.5 * (sg[0] * L * u[0] + sg[1] * W * v[0]),
                 F0[1] + 0.5 * (sg[0] * L * u[1] + sg[1] * W * v[1])];
      const np = rebuildFromFrame(d.frame, C, L, W);
      const clean = cleanLocalQuad(np, w, h);
      if (clean) { S.item.polys[S.sel].poly = clean; S.item.polys[S.sel].src = 'manual_edit'; S.localRev++; }
    } else if (d.type === 'edge') {
      if (!d.undoPushed) { snapshot(); d.undoPushed = true; }
      const i0 = d.idx, i1 = (d.idx + 1) % 4, j0 = (d.idx + 2) % 4, j1 = (d.idx + 3) % 4;
      const em = [(d.startPts[i0][0] + d.startPts[i1][0]) / 2, (d.startPts[i0][1] + d.startPts[i1][1]) / 2];
      const gm = [(d.startPts[j0][0] + d.startPts[j1][0]) / 2, (d.startPts[j0][1] + d.startPts[j1][1]) / 2];
      const C0 = d.frame.c;
      let nx = em[0] - C0[0], ny = em[1] - C0[1];
      const nn = Math.hypot(nx, ny) || 1; nx /= nn; ny /= nn;
      const span = Math.max((S.mouseImg[0] - gm[0]) * nx + (S.mouseImg[1] - gm[1]) * ny, 8);
      // 新中心：法向投影为 gm + 0.5*span*n，切向保持原中心切向坐标
      const tx = -ny, ty = nx;
      const ct = C0[0] * tx + C0[1] * ty;
      const cn = gm[0] * nx + gm[1] * ny + span / 2;
      const C = [cn * nx + ct * tx, cn * ny + ct * ty];
      const isV = Math.abs(nx * d.frame.v[0] + ny * d.frame.v[1]) > 0.7;
      const L = isV ? d.frame.L : span, W = isV ? span : d.frame.W;
      const np = rebuildFromFrame(d.frame, C, L, W);
      const clean = cleanLocalQuad(np, w, h);
      if (clean) { S.item.polys[S.sel].poly = clean; S.item.polys[S.sel].src = 'manual_edit'; S.localRev++; }
    } else if (d.type === 'rotate') {
      if (!d.undoPushed) { snapshot(); d.undoPushed = true; }
      const c = [d.center.cx, d.center.cy];
      const curA = Math.atan2(S.mouseImg[1] - c[1], S.mouseImg[0] - c[0]);
      let delta = curA - d.p0ang;
      if (!e.shiftKey) {
        const newAng = d.center.angDeg + delta * 180 / Math.PI;
        const snapped = Math.round(newAng * 2) / 2;
        delta = (snapped - d.center.angDeg) * Math.PI / 180;
      }
      const np = rotateAround(d.startPts, c, delta);
      const clean = cleanLocalQuad(np, w, h);
      if (clean) { S.item.polys[S.sel].poly = clean; S.item.polys[S.sel].src = 'manual_rot'; S.localRev++; }
    }
  }
  updateStatusBar();
  requestDraw();
});

cv.addEventListener('mouseup', (e) => {
  if (!S.item) return;
  const d = S.drag;
  if (!d) return;
  const w = S.item.w, h = S.item.h;

  if (d.type === 'draw' && S.drawing && S.drawing.kind === 'rect') {
    const a = S.drawing.start, b = S.drawing.cur;
    const pts = [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]];
    finishNewPoly(pts, 'manual');
    S.drawing = null;
  } else if (d.type === 'rot-drag') {
    const rect = cv.getBoundingClientRect();
    const P = toImg(e.clientX - rect.left, e.clientY - rect.top).map((v, i) => clamp(v, 0, i ? h : w));
    if (d.phaseAtDown === 0 && d.moved) {
      if (S.drawing && S.drawing.kind === 'rect') {
        const a = S.drawing.start, b = S.drawing.cur;
        const pts = [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]];
        finishNewPoly(pts, 'manual');
      }
      S.drawing = null;
      setTool('edit');
    } else if (S.drawing && S.drawing.kind === 'rot') {
      const sd = S.drawing;
      if (sd.phase === 0 || !sd.p1) { sd.phase = 1; sd.p1 = P; sd.cur = P; }
      else if (sd.phase === 1) {
        if (Math.hypot(P[0] - sd.p1[0], P[1] - sd.p1[1]) < 8) { S.drawing = null; toast('两点距离太近，已取消本次旋转框绘制', 'warn', 1800); }
        else { sd.phase = 2; sd.p2 = P; sd.cur = P; }
      } else if (sd.phase === 2 && sd.p1 && sd.p2) {
        const pts = rotPreview3(sd.p1, sd.p2, P);
        finishNewPoly(pts, 'manual');
        S.drawing = null;
        setTool('edit');
      }
      updateDrawHint();
    }
  } else if (d.type === 'poly-click') {
    if (Math.hypot(e.clientX - cv.getBoundingClientRect().left - d.sx, e.clientY - cv.getBoundingClientRect().top - d.sy) < 6) {
      if (!S.drawing || S.drawing.kind !== 'poly') S.drawing = {kind: 'poly', pts: []};
      S.drawing.pts.push(d.p);
      if (S.drawing.pts.length === 4) {
        const pts = S.drawing.pts.slice();
        S.drawing = null;
        finishNewPoly(pts, 'manual');
        setTool('edit');
      } else updateDrawHint();
    }
  }

  S.drag = null;
  try { cv.releasePointerCapture(e.pointerId); } catch (_) {}
  if (S.item.polys[S.sel] && S.localRev !== S.savedRev) markDirty(160);
  renderPanels(); requestDraw();
});

cv.addEventListener('mouseleave', () => { S.mouseIn = false; requestDraw(); });
window.addEventListener('resize', () => resizeCanvas());
document.addEventListener('visibilitychange', () => { if (!document.hidden) resizeCanvas(); });
window.addEventListener('focus', () => resizeCanvas());

function finishNewPoly(ptsPx, src) {
  const clean = cleanLocalQuad(ptsPx, S.item.w, S.item.h);
  if (!clean) { toast('框太小或形状退化，已忽略（请重新画一个更大的框）', 'warn'); return; }
  snapshot();
  S.item.polys.push({cls: S.curCls, poly: clean, src: src || 'manual', conf: 1.0});
  S.sel = S.item.polys.length - 1;
  markDirty(120);
  renderPanels(); requestDraw();
}

function duplicateSelected(dx = 18, dy = 18) {
  if (!S.item || S.sel < 0 || !S.item.polys[S.sel]) return;
  const b = S.item.polys[S.sel];
  snapshot();
  const pts = toPxPoly(b.poly, S.item.w, S.item.h).map((p) => [p[0] + dx, p[1] + dy]);
  const clean = cleanLocalQuad(pts, S.item.w, S.item.h) || b.poly.map((q) => q.slice());
  S.item.polys.push({cls: b.cls, poly: clean, src: 'manual_dup', conf: 1.0});
  S.sel = S.item.polys.length - 1;
  markDirty(150); renderPanels(); requestDraw();
}

async function doSnap() {
  if (!S.item || S.sel < 0 || !S.item.polys[S.sel]) {
    toast('请先点击选中一个要吸附的框', 'warn'); return;
  }
  await saveNow('save');  // 确保状态一致
  const b = S.item.polys[S.sel];
  const btn = $('btn-snap');
  btn.disabled = true; btn.textContent = '吸附中…';
  try {
    const r = await fetch('/api/snap', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id: S.curId, cls: b.cls, poly: b.poly}),
    });
    const data = await r.json();
    if (!data.ok) { toast(data.error || '吸附未成功', 'warn', 4500); return; }
    snapshot();
    S.item.polys[S.sel].poly = data.poly;
    S.item.polys[S.sel].src = 'snap_copper';
    markDirty(60); renderPanels(); requestDraw();
    toast(`铜线吸附完成：线像素 ${data.line_pixels}，新框长${data.long_px.toFixed(0)}×宽${data.short_px.toFixed(0)}px（宽${(data.short_px * 640 / S.item.w).toFixed(1)}@640），∠${data.angle.toFixed(1)}°；可 Ctrl+Z 撤销`, 'ok', 4200);
    if (data.tip) toast(data.tip, 'warn', 7000);
  } catch (e) {
    toast('吸附请求失败：' + e.message, 'err');
  } finally {
    btn.disabled = false; btn.textContent = '🧲 铜线吸附';
  }
}

/* ---------------- 审计弹窗 ---------------- */
async function openAudit() {
  $('modal-audit').classList.remove('hidden');
  $('audit-content').innerHTML = '正在全库计算（约 1~3 秒）…';
  await saveNow('save');
  try {
    const r = await fetch('/api/audit?save=1');
    const d = await r.json();
    const b2 = d.bimodal['2'], b3 = d.bimodal['3'];
    const bc = d.box_counts;
    const names = ['Normal', '位移1', '左2', '右3', '线4', '缺5'];
    let boxRowT = '', boxRowV = '';
    for (let i = 0; i < 6; i++) { boxRowT += `<td>${bc.train[i] || 0}</td>`; boxRowV += `<td>${bc.val[i] || 0}</td>`; }
    $('audit-content').innerHTML = `
      <p>总体硬项结论：${d.ok ? '<span class="pass-pill">PASS（无硬冲突、无 train/val 宽窄错位；尺寸/重叠软提醒请结合官方口径复核）</span>' : '<span class="fail-pill">存在硬项问题</span>'}</p>
      <p>复核进度：已复核 <b>${d.status_counts.accepted}</b> / 700，待确认 ${d.status_counts.flagged}，未复核 ${d.status_counts.unreviewed}。
         报告文件：<code>${d.report_md}</code>，逐框变更表：<code>${d.changes_csv}</code></p>
      <h4>防历史错误关键指标</h4>
      <table>
        <tr><th>检查项</th><th>当前结果</th></tr>
        <tr><td>1+5 共存 / 0 类混框硬冲突（未写入标签的图）</td><td>${d.hard_items.length} ${d.hard_items.length ? '→ ' + d.hard_items.slice(0, 3).join('；') : ''}</td></tr>
        <tr><td>跨类/同类框重叠交叉数（OVERLAP_BOX 软提示）</td><td>${d.soft_warning_counts.OVERLAP_BOX || 0}</td></tr>
        <tr><td>0/5 类模板尺寸偏离提示（NORMAL_SIZE / MISS_SIZE）</td><td>${(d.soft_warning_counts.NORMAL_SIZE || 0) + (d.soft_warning_counts.MISS_SIZE || 0)}（0类 ${d.soft_warning_counts.NORMAL_SIZE || 0}，5类 ${d.soft_warning_counts.MISS_SIZE || 0}）</td></tr>
        <tr><td>2/3 与对应焊盘几乎不接触（PAD_FAR，软提示）</td><td>${d.pad_far_count || 0} ${d.pad_miss_samples && d.pad_miss_samples.length ? '→ ' + d.pad_miss_samples.slice(0, 2).join('；') : ''}</td></tr>
        <tr><td>2 类短边中位数（train / val / 差值）</td><td>${b2.train_med} / ${b2.val_med} px@640（差 ${b2.diff} px）${b2.ok ? '✔' : '✘ 错位'}</td></tr>
        <tr><td>3 类短边中位数（train / val / 差值）</td><td>${b3.train_med} / ${b3.val_med} px@640（差 ${b3.diff} px）${b3.ok ? '✔' : '✘ 错位'}</td></tr>
        <tr><td>相对 labels_v3 的改动统计</td><td>${JSON.stringify(d.diff_vs_labels_v3)}</td></tr>
        <tr><td>非阻断提示（供人工抽查）</td><td>${JSON.stringify(d.soft_warning_counts)}</td></tr>
      </table>
      <h4>当前类别框数</h4>
      <table><tr><th>split</th>${names.map((n) => `<th>${n}</th>`).join('')}</tr>
      <tr><td>train</td>${boxRowT}</tr><tr><td>val</td>${boxRowV}</tr></table>
    `;
  } catch (e) {
    $('audit-content').textContent = '审计失败：' + e.message;
  }
}

/* ---------------- 快捷键 ---------------- */
window.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) || '';
  const typing = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
  if (e.key === 'Escape') {
    if (typing) { e.target.blur(); return; }
    if (S.drawing) { S.drawing = null; updateDrawHint(); requestDraw(); }
    else { S.sel = -1; renderPanels(); requestDraw(); }
    document.querySelectorAll('.modal').forEach((m) => m.classList.add('hidden'));
    return;
  }
  if (typing) return;

  if (e.code === 'Space') {
    if (!S.spaceDown) { S.spaceDown = true; cv.style.cursor = 'grab'; }
    e.preventDefault(); return;
  }
  const k = e.key.toLowerCase();
  // 拦截 Ctrl/Cmd + '+'/'-'/'=' 误触浏览器缩放，但保留 Ctrl+0 让用户可一键恢复 100%
  if ((e.ctrlKey || e.metaKey) && ['+', '=', '-', '_', 'add', 'subtract'].includes(k)) {
    e.preventDefault(); return;
  }
  if (['arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
    e.preventDefault(); return;
  }
  if ((e.ctrlKey || e.metaKey) && k === 's') { e.preventDefault(); saveNow('save').then(() => toast('已手动保存', 'ok', 1200)); return; }
  if ((e.ctrlKey || e.metaKey) && k === 'z' && !e.shiftKey) { e.preventDefault(); doUndo(); return; }
  if ((e.ctrlKey || e.metaKey) && (k === 'y' || (k === 'z' && e.shiftKey))) { e.preventDefault(); doRedo(); return; }
  if ((e.ctrlKey || e.metaKey) && k === 'c') {
    if (S.sel >= 0 && S.item && S.item.polys[S.sel]) { S.clipboard = {cls: S.item.polys[S.sel].cls, pts: toPxPoly(S.item.polys[S.sel].poly, S.item.w, S.item.h)}; toast('已复制框', 'info', 1000); }
    return;
  }
  if ((e.ctrlKey || e.metaKey) && k === 'v') {
    if (S.clipboard && S.item) {
      snapshot();
      const off = (S.clipboard.from === S.curId) ? 18 : 0;
      S.clipboard.from = S.curId;
      const clean = cleanLocalQuad(S.clipboard.pts.map((p) => [p[0] + off, p[1] + off]), S.item.w, S.item.h);
      if (clean) { S.item.polys.push({cls: S.clipboard.cls, poly: clean, src: 'manual_paste', conf: 1.0}); S.sel = S.item.polys.length - 1; markDirty(120); renderPanels(); requestDraw(); }
    }
    return;
  }
  if ((e.ctrlKey || e.metaKey) && k === 'd') { e.preventDefault(); duplicateSelected(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;

  if (k >= '0' && k <= '5') { setClassOfSelectedOrDefault(parseInt(k, 10)); return; }
  switch (k) {
    case 'v': setTool('edit'); break;
    case 'r': setTool('rect'); break;
    case 'o': setTool('rot'); break;
    case 'p': case 'w': setTool('poly'); break;
    case 'h': setTool('pan'); break;
    case 'a': navImage(-1); break;
    case 'd': navImage(1); break;
    case 'q': acceptNext(); break;
    case 'x': flagNext(); break;
    case 'u':
      if (S.item) { snapshot(); S.item.polys = deepCopy(S.item.orig); S.sel = -1; markDirty(100); renderPanels(); requestDraw(); toast('已恢复为 labels_v3 初始框（Ctrl+Z 可撤销）', 'info'); }
      break;
    case 'f': fitView(); break;
    case 'delete': case 'backspace':
      if (S.drawing && S.drawing.kind === 'poly') { S.drawing.pts.pop(); if (!S.drawing.pts.length) S.drawing = null; updateDrawHint(); requestDraw(); }
      else deleteBox();
      break;
    case '[': rotateSelectedBy(e.shiftKey ? -5 : -1); break;
    case ']': rotateSelectedBy(e.shiftKey ? 5 : 1); break;
    case 'arrowleft':
      if (S.sel >= 0) moveSelectedBy(e.shiftKey ? -10 : -1, 0); else navImage(-1);
      break;
    case 'arrowright':
      if (S.sel >= 0) moveSelectedBy(e.shiftKey ? 10 : 1, 0); else navImage(1);
      break;
    case 'arrowup': if (S.sel >= 0) { e.preventDefault(); moveSelectedBy(0, e.shiftKey ? -10 : -1); } break;
    case 'arrowdown': if (S.sel >= 0) { e.preventDefault(); moveSelectedBy(0, e.shiftKey ? 10 : 1); } break;
    case '?': $('modal-help').classList.toggle('hidden'); break;
    case 'enter':
      if (S.drawing && S.drawing.kind === 'poly' && S.drawing.pts.length === 4) {
        const pts = S.drawing.pts.slice(); S.drawing = null; finishNewPoly(pts); setTool('edit');
      }
      break;
  }
});
window.addEventListener('keyup', (e) => {
  if (e.code === 'Space') { S.spaceDown = false; cv.style.cursor = S.tool === 'pan' ? 'grab' : (S.tool === 'edit' ? 'default' : 'crosshair'); }
});
window.addEventListener('beforeunload', (e) => {
  if (S.item && S.localRev !== S.savedRev) {
    // 尝试同步触发一次 keepalive 保存
    try {
      fetch('/api/item/' + encodeURIComponent(S.curId), {
        method: 'POST', headers: {'Content-Type': 'application/json'}, keepalive: true,
        body: JSON.stringify({action: 'save', polys: S.item.polys, note: $('note-input').value, status: S.item.status}),
      });
    } catch (_) {}
  }
});

function rotateSelectedBy(deg) {
  if (!S.item || S.sel < 0 || !S.item.polys[S.sel]) return;
  snapshot();
  const pts = toPxPoly(S.item.polys[S.sel].poly, S.item.w, S.item.h);
  const r = minAreaRectDims(pts);
  const clean = cleanLocalQuad(rectFromDims(r.cx, r.cy, r.long, r.short, r.angDeg + deg), S.item.w, S.item.h);
  if (clean) { S.item.polys[S.sel].poly = clean; markDirty(220); renderPanels(); requestDraw(); }
}
function moveSelectedBy(dx, dy) {
  if (!S.item || S.sel < 0 || !S.item.polys[S.sel]) return;
  snapshot();
  const pts = toPxPoly(S.item.polys[S.sel].poly, S.item.w, S.item.h).map((p) => [p[0] + dx, p[1] + dy]);
  const clean = cleanLocalQuad(pts, S.item.w, S.item.h);
  if (clean) { S.item.polys[S.sel].poly = clean; markDirty(220); updateStatusBar(); requestDraw(); }
}

/* ---------------- 事件绑定与启动 ---------------- */
document.querySelectorAll('.tool-btn').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.tool)));
$('btn-prev').addEventListener('click', () => navImage(-1));
$('btn-next').addEventListener('click', () => navImage(1));
$('btn-undo').addEventListener('click', doUndo);
$('btn-redo').addEventListener('click', doRedo);
$('btn-dup').addEventListener('click', () => duplicateSelected());
$('btn-snap').addEventListener('click', doSnap);
$('btn-del').addEventListener('click', () => deleteBox());
$('btn-accept').addEventListener('click', acceptNext);
$('btn-flag').addEventListener('click', flagNext);
$('btn-reset').addEventListener('click', () => {
  if (!S.item) return;
  snapshot(); S.item.polys = deepCopy(S.item.orig); S.sel = -1; markDirty(80); renderPanels(); requestDraw();
  toast('已恢复为 labels_v3 初始框（Ctrl+Z 可撤销）', 'info');
});
$('btn-zoom-in').addEventListener('click', () => zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, 1.25));
$('btn-zoom-out').addEventListener('click', () => zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, 0.8));
$('btn-fit').addEventListener('click', fitView);
$('btn-reset-view').addEventListener('click', resetAllView);
$('btn-100').addEventListener('click', () => {
  zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, 1 / S.scale);
});
$('btn-help').addEventListener('click', () => $('modal-help').classList.remove('hidden'));
$('btn-audit').addEventListener('click', openAudit);
$('btn-add-manual').addEventListener('click', () => {
  if (!S.item) return;
  const cx = S.item.w / 2, cy = S.item.h / 2;
  finishNewPoly(rectFromDims(cx, cy, 900, 240, 0), 'manual');
  S.autoFit = false;
  S.scale = Math.min(S.scale * 1.3, 2);
  S.tx = cv.clientWidth / 2 - cx * S.scale; S.ty = cv.clientHeight / 2 - cy * S.scale;
  updateZoomLabel(); requestDraw();
});
document.querySelectorAll('[data-close]').forEach((b) => b.addEventListener('click', () => $(b.dataset.close).classList.add('hidden')));
$('filter-select').addEventListener('change', (e) => { S.filter = e.target.value; renderSidebarList(); });
$('search-input').addEventListener('input', (e) => { S.query = e.target.value; renderSidebarList(); });

$('ck-pads').addEventListener('change', (e) => { S.showPads = e.target.checked; requestDraw(); });
$('ck-copper').addEventListener('change', (e) => { S.showCopper = e.target.checked; if (S.showCopper) loadCopper(); else requestDraw(); });
$('ck-fill').addEventListener('change', (e) => { S.showFill = e.target.checked; requestDraw(); });
$('ck-label').addEventListener('change', (e) => { S.showLabel = e.target.checked; requestDraw(); });
$('ck-cross').addEventListener('change', (e) => { S.crosshair = e.target.checked; requestDraw(); });
$('ck-raw').addEventListener('change', (e) => { S.rawMode = e.target.checked; loadImage(); });
$('rg-bright').addEventListener('input', (e) => { S.bright = parseInt(e.target.value, 10); requestDraw(); });
$('rg-contrast').addEventListener('input', (e) => { S.contrast = parseInt(e.target.value, 10); requestDraw(); });
$('note-input').addEventListener('input', () => { if (S.item) { S.item.note = $('note-input').value; markDirty(500); } });

new ResizeObserver(() => resizeCanvas()).observe($('center-wrap'));

async function init() {
  resizeCanvas();
  const r = await fetch('/api/state');
  S.summary = await r.json();
  S.order = S.summary.order;
  S.briefs = S.summary.items;
  updateStats();
  buildSidebarDOM();
  renderSidebarList();
  renderClassButtons();
  let first = S.order[0];
  if (location.hash.length > 1) {
    const hk = decodeURIComponent(location.hash.slice(1));
    if (S.order.includes(hk)) first = hk;
  }
  await openItem(first);
}
init();
