(() => {
  'use strict';

  const CLASSES = [
    'Normal_Coil', 'Coil_displacement', 'Left_Pad_Stray_Copper',
    'Right_Pad_Stray_Copper', 'Coil_Stray_Copper', 'Coil_missing'
  ];
  const COLORS = ['#4ade80', '#facc15', '#38bdf8', '#f472b6', '#c084fc', '#fb923c'];
  const FEAT_DEFS = [
    ['coil', '环带铜色', v => (v < 5 ? 'warn' : '')],
    ['tail_lines', '长丝段数', v => (v > 0 ? 'warn' : '')],
    ['band_area', '铜带块', v => (v > 400 ? 'warn' : '')],
    ['ring_cx', '环心 x', null],
    ['ring_cy', '环心 y', null],
  ];
  const CORNER_SIGNS = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

  const $ = id => document.getElementById(id);
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const canvasWrap = $('canvasWrap');

  let S = { split: window.__SPLIT__ || 'all', order: [], stats: {}, items: {} };
  let queue = [];
  let splitFilter = 'all';
  let statusFilter = 'pending';
  let classFilter = 'all';

  let cur = null;
  let sel = -1;
  let editMode = false;
  let drawMode = false;
  let drawKind = 'rect'; // 'rect' | 'obb'
  let slantPending = null; // { a:[nx,ny], b:[nx,ny], last:[nx,ny] }
  let img = new Image();
  let imgReady = false;
  let view = { scale: 1, ox: 0, oy: 0, fit: true };
  let dpr = window.devicePixelRatio || 1;
  let dragging = null;
  let spaceDown = false;
  let undoStack = [];
  let saveTimer = null;
  let savePromise = null;
  let toastTimer = null;
  let lastMouse = [0, 0];

  // ---------------------------------------------------------------- utils
  const clamp01 = v => v < 0 ? 0 : (v > 1 ? 1 : v);
  const clone = o => JSON.parse(JSON.stringify(o));
  const esc = s => String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  function rgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }

  function labelName(file) {
    return file.slice(0, file.lastIndexOf('.')) + '.txt';
  }

  async function api(url, body) {
    const opts = body === undefined ? {} : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    };
    let r;
    try { r = await fetch(url, opts); }
    catch (e) { throw new Error('网络请求失败'); }
    let j = null;
    try { j = await r.json(); } catch (e) { /* non-json */ }
    if (!r.ok || (j && j.ok === false)) {
      throw new Error((j && j.error) || ('HTTP ' + r.status));
    }
    return j;
  }

  function snapshot() {
    return { file: curKey(), status: cur.status, polys: clone(cur.polys), note: cur.note || '' };
  }
  function pushUndoObj(s) {
    undoStack.push(s);
    if (undoStack.length > 80) undoStack.shift();
  }
  function pushUndo() { if (cur) pushUndoObj(snapshot()); }

  function toast(msg, isErr) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.toggle('err', !!isErr);
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2300);
  }

  function splitOf(f) {
    const it = S.items[f];
    return (it && it.split) || S.split || 'val';
  }

  function curKey() {
    return cur ? (cur.id || cur.file) : '';
  }

  // ---------------------------------------------------------------- geometry
  function normAngle(deg) {
    let a = deg % 180;
    if (a > 90) a -= 180;
    if (a <= -90) a += 180;
    return a;
  }

  function withinImage(pts) {
    return pts.every(([x, y]) => x >= -1e-6 && x <= 1 + 1e-6 && y >= -1e-6 && y <= 1 + 1e-6);
  }

  // 由四点归一化多边形求旋转矩形框架（像素坐标）
  function frameOfPoly(poly, W, H) {
    const P = poly.map(([x, y]) => [x * W, y * H]);
    const cx = (P[0][0] + P[1][0] + P[2][0] + P[3][0]) / 4;
    const cy = (P[0][1] + P[1][1] + P[2][1] + P[3][1]) / 4;
    const sorted = P.slice().sort((a, b) =>
      Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
    const eA = [sorted[1][0] - sorted[0][0], sorted[1][1] - sorted[0][1]];
    const eB = [sorted[2][0] - sorted[1][0], sorted[2][1] - sorted[1][1]];
    const lenA = Math.hypot(eA[0], eA[1]);
    const lenB = Math.hypot(eB[0], eB[1]);
    let u;
    if (lenA >= lenB) {
      u = [eA[0] / (lenA || 1), eA[1] / (lenA || 1)];
    } else {
      u = [eB[0] / (lenB || 1), eB[1] / (lenB || 1)];
    }
    let angleDeg = normAngle(Math.atan2(u[1], u[0]) * 180 / Math.PI);
    const rad = angleDeg * Math.PI / 180;
    u = [Math.cos(rad), Math.sin(rad)];
    const v = [-u[1], u[0]];
    const ext = vec => Math.max(...P.map(p => Math.abs((p[0] - cx) * vec[0] + (p[1] - cy) * vec[1])));
    const a = ext(u), b = ext(v);
    return {
      W, H, cx, cy, ux: u[0], uy: u[1], vx: v[0], vy: v[1], a, b, angleDeg
    };
  }

  function frameCornersPx(fr) {
    return CORNER_SIGNS.map(([sa, sb]) => [
      fr.cx + sa * fr.a * fr.ux + sb * fr.b * fr.vx,
      fr.cy + sa * fr.a * fr.uy + sb * fr.b * fr.vy
    ]);
  }

  function polyFromPx(pts, W, H, doClamp) {
    return pts.map(([x, y]) => {
      const nx = x / W, ny = y / H;
      return doClamp ? [clamp01(nx), clamp01(ny)] : [nx, ny];
    });
  }

  function geomOfPoly(poly, W, H) {
    const fr = frameOfPoly(poly, W, H);
    return { angle: normAngle(fr.angleDeg), length: 2 * fr.a, width: 2 * fr.b };
  }

  function slantGeom(a, b, p, W, H) {
    const ax = a[0] * W, ay = a[1] * H, bx = b[0] * W, by = b[1] * H, px = p[0] * W, py = p[1] * H;
    const ex = bx - ax, ey = by - ay;
    const L = Math.hypot(ex, ey);
    if (L < 1e-6) return null;
    const nx = -ey / L, ny = ex / L;
    const w = (px - bx) * nx + (py - by) * ny;
    return {
      L, w,
      corners: [[ax, ay], [bx, by], [bx + nx * w, by + ny * w], [ax + nx * w, ay + ny * w]]
    };
  }

  // ---------------------------------------------------------------- state
  function recount() {
    const s = { pending: 0, accepted: 0, rejected: 0, flagged: 0, train: 0, val: 0 };
    for (const f of S.order) {
      const it = S.items[f];
      if (!it) continue;
      if (s[it.status] !== undefined) s[it.status]++;
      if ((it.flags || []).length) s.flagged++;
      const sp = it.split || S.split;
      if (s[sp] !== undefined) s[sp]++;
    }
    S.stats = s;
  }

  function applySummary(file, item) {
    const s = S.items[file];
    if (!s) return;
    s.status = item.status;
    s.n = item.polys.length;
    s.classes = [...new Set(item.polys.map(p => p.cls))].sort();
    s.note = item.note;
    s.updated_at = item.updated_at;
    if (item.split) s.split = item.split;
  }

  async function refreshState() {
    const d = await api('/api/state');
    S = d;
  }

  function classMatch(classes, k) {
    if (!k || k === 'all') return true;
    const cs = classes || [];
    if (k === 'normal') return cs.length === 1 && cs[0] === 0;
    if (k === 'defect') return cs.some(c => c !== 0);
    if (k === 'c234') return cs.some(c => c === 2 || c === 3 || c === 4);
    return true;
  }

  function rebuildQueue() {
    queue = S.order.filter(f => {
      const it = S.items[f];
      if (!it) return false;
      if (splitFilter !== 'all' && splitOf(f) !== splitFilter) return false;
      if (statusFilter !== 'all' && it.status !== statusFilter) return false;
      if (!classMatch(it.classes || [], classFilter)) return false;
      return true;
    });
    renderFilters();
  }

  function applyFilterChange() {
    rebuildQueue();
    recount();
    if (!queue.length) { showEmpty(); return; }
    if (cur && queue.includes(curKey())) { renderChrome(); return; }
    openFile(queue[0]);
  }

  // ---------------------------------------------------------------- view / coords
  function fitView() {
    if (!cur) return;
    const r = canvasWrap.getBoundingClientRect();
    const cw = Math.max(40, r.width), ch = Math.max(40, r.height);
    const pad = 16;
    const s = Math.min((cw - pad * 2) / cur.w, (ch - pad * 2) / cur.h);
    view.scale = s;
    view.ox = (cw - cur.w * s) / 2;
    view.oy = (ch - cur.h * s) / 2;
    view.fit = true;
    updateZoomLabel();
  }

  function toScreen(nx, ny) {
    return [view.ox + nx * cur.w * view.scale, view.oy + ny * cur.h * view.scale];
  }
  function pxToScreen(px, py) {
    return [view.ox + px * view.scale, view.oy + py * view.scale];
  }
  function screenToPx(sx, sy) {
    return [(sx - view.ox) / view.scale, (sy - view.oy) / view.scale];
  }
  function toNorm(sx, sy) {
    return [(sx - view.ox) / (cur.w * view.scale), (sy - view.oy) / (cur.h * view.scale)];
  }

  function pointInPoly(x, y, poly) {
    const dw = cur.w * view.scale, dh = cur.h * view.scale;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = view.ox + poly[i][0] * dw, yi = view.oy + poly[i][1] * dh;
      const xj = view.ox + poly[j][0] * dw, yj = view.oy + poly[j][1] * dh;
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
  }

  function updateZoomLabel() {
    $('zoomLabel').textContent = Math.round(view.scale * 100) + '%';
  }

  function zoomAt(x, y, f) {
    const ns = Math.min(6, Math.max(0.03, view.scale * f));
    const k = ns / view.scale;
    view.ox = x - (x - view.ox) * k;
    view.oy = y - (y - view.oy) * k;
    view.scale = ns;
    view.fit = false;
    updateZoomLabel();
    draw();
  }
  function zoomCenter(f) {
    const r = canvasWrap.getBoundingClientRect();
    zoomAt(r.width / 2, r.height / 2, f);
  }

  function roundRect(x, y, w, h, rad) {
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function rotHandleInfo() {
    if (!cur || sel < 0 || !cur.polys[sel]) return null;
    const fr = frameOfPoly(cur.polys[sel].poly, cur.w, cur.h);
    // 旋转手柄放在偏上方的一侧
    const sv = fr.vy > 0 ? -1 : 1;
    const offPx = 28 / view.scale; // 28 screen px
    const hx = fr.cx + fr.vx * sv * (fr.b + offPx);
    const hy = fr.cy + fr.vy * sv * (fr.b + offPx);
    const mx = fr.cx + fr.vx * sv * fr.b;
    const my = fr.cy + fr.vy * sv * fr.b;
    return { s: pxToScreen(hx, hy), m: pxToScreen(mx, my), fr };
  }

  // ---------------------------------------------------------------- draw
  function draw() {
    const r = canvasWrap.getBoundingClientRect();
    const cw = Math.max(1, r.width), ch = Math.max(1, r.height);
    const tw = Math.round(cw * dpr), th = Math.round(ch * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw; canvas.height = th;
    }
    canvas.style.width = cw + 'px';
    canvas.style.height = ch + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    if (!cur || !imgReady) { updateGeom(); return; }

    const dw = cur.w * view.scale, dh = cur.h * view.scale;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, view.ox, view.oy, dw, dh);

    for (let i = 0; i < cur.polys.length; i++) {
      const p = cur.polys[i];
      const color = COLORS[p.cls] || '#ffffff';
      const isSel = i === sel;
      const pts = p.poly.map(([x, y]) => [view.ox + x * dw, view.oy + y * dh]);
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let k = 1; k < pts.length; k++) ctx.lineTo(pts[k][0], pts[k][1]);
      ctx.closePath();
      ctx.fillStyle = rgba(color, isSel ? 0.20 : 0.10);
      ctx.fill();
      ctx.lineWidth = isSel ? 3 : 2;
      ctx.strokeStyle = color;
      ctx.stroke();

      if (isSel) {
        for (let k = 0; k < pts.length; k++) {
          if (editMode) {
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(pts[k][0] - 4.5, pts[k][1] - 4.5, 9, 9);
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = '#0b0e13';
            ctx.strokeRect(pts[k][0] - 4.5, pts[k][1] - 4.5, 9, 9);
          } else {
            ctx.beginPath();
            ctx.arc(pts[k][0], pts[k][1], 4, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = '#0b0e13';
            ctx.stroke();
          }
        }
      }

      // label chip
      let top = pts[0];
      for (const q of pts) if (q[1] < top[1] || (q[1] === top[1] && q[0] < top[0])) top = q;
      const text = `${p.cls} ${CLASSES[p.cls]}`;
      ctx.font = '600 12px -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
      const tW = ctx.measureText(text).width;
      let bx = Math.min(Math.max(top[0] - 2, 3), cw - tW - 16);
      let by = Math.min(Math.max(top[1] - 24, 3), ch - 23);
      ctx.fillStyle = 'rgba(10,13,18,0.84)';
      roundRect(bx, by, tW + 12, 20, 4);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, bx + 6, by + 10.5);
    }

    // 旋转手柄（选中框 + 编辑模式）
    if (editMode && sel >= 0 && cur.polys[sel]) {
      const rh = rotHandleInfo();
      if (rh) {
        ctx.save();
        ctx.strokeStyle = 'rgba(255,255,255,0.75)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(rh.m[0], rh.m[1]);
        ctx.lineTo(rh.s[0], rh.s[1]);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(rh.s[0], rh.s[1], 8, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(10,13,18,0.92)';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 12px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('↻', rh.s[0], rh.s[1] + 0.5);
        ctx.restore();
      }
    }

    // 普通矩形绘制预览
    if (dragging && dragging.type === 'draw') {
      const x0 = Math.min(dragging.x0, dragging.x1), y0 = Math.min(dragging.y0, dragging.y1);
      const w = Math.abs(dragging.x1 - dragging.x0), h = Math.abs(dragging.y1 - dragging.y0);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = COLORS[0];
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0, y0, w, h);
      ctx.setLineDash([]);
    }

    // 斜框第一步：拖边预览
    if (dragging && dragging.type === 'slant') {
      const A = toScreen(dragging.a[0], dragging.a[1]);
      const B = toScreen(dragging.b[0], dragging.b[1]);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = COLORS[2];
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(A[0], A[1]);
      ctx.lineTo(B[0], B[1]);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const P of [A, B]) {
        ctx.beginPath();
        ctx.arc(P[0], P[1], 4, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
      }
      ctx.restore();
    }

    // 斜框第二步：移动鼠标调宽度预览
    if (slantPending) {
      const A = toScreen(slantPending.a[0], slantPending.a[1]);
      const B = toScreen(slantPending.b[0], slantPending.b[1]);
      const g = slantGeom(slantPending.a, slantPending.b, slantPending.last, cur.w, cur.h);
      ctx.save();
      if (g) {
        const pts = g.corners.map(([px, py]) => pxToScreen(px, py));
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let k = 1; k < pts.length; k++) ctx.lineTo(pts[k][0], pts[k][1]);
        ctx.closePath();
        ctx.fillStyle = rgba(COLORS[2], 0.16);
        ctx.fill();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = COLORS[2];
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#ffffff';
        ctx.font = '11px sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText('宽 ' + Math.round(Math.abs(g.w)) + 'px', pts[1][0] + 6, pts[1][1] - 4);
      }
      ctx.setLineDash([]);
      ctx.strokeStyle = COLORS[2];
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(A[0], A[1]);
      ctx.lineTo(B[0], B[1]);
      ctx.stroke();
      for (const P of [A, B]) {
        ctx.beginPath();
        ctx.arc(P[0], P[1], 4, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
      }
      ctx.restore();
    }

    updateGeom();
  }

  function updateGeom() {
    const el = $('selGeom');
    if (!el) return;
    if (!cur) { el.textContent = ''; return; }
    if (sel >= 0 && cur.polys[sel]) {
      const gm = geomOfPoly(cur.polys[sel].poly, cur.w, cur.h);
      el.textContent = ` · 选中：${gm.angle.toFixed(1)}° / ${Math.round(gm.length)}×${Math.round(gm.width)}px`;
    } else if (cur.polys.length) {
      el.textContent = ' · 点选框看角度/尺寸';
    } else {
      el.textContent = ' · 无框';
    }
  }

  // ---------------------------------------------------------------- render UI
  function renderFilters() {
    recount();
    const spCounts = { all: S.order.length, train: 0, val: 0 };
    for (const f of S.order) {
      const sp = splitOf(f);
      if (spCounts[sp] !== undefined) spCounts[sp]++;
    }
    const matchSplit = f => splitFilter === 'all' || splitOf(f) === splitFilter;
    const matchStatus = f => statusFilter === 'all' || S.items[f].status === statusFilter;
    const statusCounts = { all: 0, pending: 0, accepted: 0, rejected: 0 };
    for (const f of S.order) {
      if (!matchSplit(f)) continue;
      statusCounts.all++;
      if (statusCounts[S.items[f].status] !== undefined) statusCounts[S.items[f].status]++;
    }
    const classCounts = { all: 0, normal: 0, defect: 0, c234: 0 };
    for (const f of S.order) {
      if (!matchSplit(f) || !matchStatus(f)) continue;
      const cs = S.items[f].classes || [];
      classCounts.all++;
      if (classMatch(cs, 'normal')) classCounts.normal++;
      if (classMatch(cs, 'defect')) classCounts.defect++;
      if (classMatch(cs, 'c234')) classCounts.c234++;
    }

    const chip = (type, k, label, cnt) => {
      const active = (type === 'split' ? splitFilter : type === 'status' ? statusFilter : classFilter) === k;
      return `<button class="filter-chip ${active ? 'active' : ''}" data-type="${type}" data-k="${k}">` +
        `${label}<span class="cnt">${cnt}</span></button>`;
    };
    const html =
      `<div class="filter-group"><span class="filter-label">数据</span>` +
        chip('split', 'all', '全部', spCounts.all) +
        chip('split', 'train', 'train', spCounts.train) +
        chip('split', 'val', 'val', spCounts.val) +
      `</div>` +
      `<div class="filter-group"><span class="filter-label">状态</span>` +
        chip('status', 'all', '全部', statusCounts.all) +
        chip('status', 'pending', '待审', statusCounts.pending) +
        chip('status', 'accepted', '已接受', statusCounts.accepted) +
        chip('status', 'rejected', '已拒绝', statusCounts.rejected) +
      `</div>` +
      `<div class="filter-group"><span class="filter-label">类别</span>` +
        chip('class', 'all', '全部', classCounts.all) +
        chip('class', 'c234', '2/3/4类', classCounts.c234) +
        chip('class', 'defect', '含缺陷', classCounts.defect) +
        chip('class', 'normal', 'normal', classCounts.normal) +
      `</div>`;
    $('filterBox').innerHTML = html;
    $('filterBox').querySelectorAll('.filter-chip').forEach(b => {
      b.addEventListener('click', () => {
        const t = b.dataset.type, k = b.dataset.k;
        if (t === 'split') splitFilter = k;
        else if (t === 'status') statusFilter = k;
        else classFilter = k;
        applyFilterChange();
      });
    });
  }

  function renderChrome() {
    recount();
    const st = S.stats, total = S.order.length || 0;
    $('statsText').textContent = `待审 ${st.pending} · 已接受 ${st.accepted} · 已拒绝 ${st.rejected} · 共 ${total}（train ${st.train || 0} / val ${st.val || 0}）`;
    const done = (st.accepted || 0) + (st.rejected || 0);
    $('progressBar').style.width = total ? (done / total * 100).toFixed(1) + '%' : '0%';
    const sb = $('splitBadge');
    if (sb) sb.textContent = cur ? splitOf(curKey()) : 'all';

    const pill = $('statusPill');
    if (!cur) {
      pill.classList.add('hidden');
      $('fileName').textContent = '—';
      $('filePos').textContent = '';
      $('labelState').textContent = '';
      $('badgeEdit').classList.add('hidden');
      $('badgeDraw').classList.add('hidden');
      $('btnEdit').classList.remove('active');
      $('btnAdd').classList.remove('active');
      const br = $('btnAddRot');
      if (br) br.classList.remove('active');
      return;
    }
    $('fileName').textContent = cur.file;
    const qi = queue.indexOf(curKey());
    $('filePos').textContent = `${splitOf(curKey())} · ${qi >= 0 ? qi + 1 : '–'} / ${queue.length}`;
    pill.classList.remove('hidden', 'pill-pending', 'pill-accepted', 'pill-rejected');
    pill.classList.add('pill-' + cur.status);
    const stText = cur.status === 'accepted' ? '已接受' : cur.status === 'rejected' ? '已拒绝' : '待审';
    pill.textContent = stText;
    const infoPill = document.getElementById('infoPill');
    if (infoPill) {
      infoPill.className = 'pill pill-' + cur.status;
      infoPill.textContent = stText;
    }
    $('badgeEdit').classList.toggle('hidden', !editMode);
    $('badgeDraw').classList.toggle('hidden', !drawMode);
    $('badgeDraw').textContent = drawKind === 'obb' ? '斜框模式 · 拖边再定宽' : '画框模式 · 拖拽矩形';
    $('btnEdit').classList.toggle('active', editMode);
    $('btnAdd').classList.toggle('active', drawMode && drawKind === 'rect');
    const br = $('btnAddRot');
    if (br) br.classList.toggle('active', drawMode && drawKind === 'obb');
    if (cur.status === 'accepted') {
      $('labelState').textContent = `已写出 data/labels_v2/${splitOf(curKey())}/${labelName(cur.file)}`;
    } else if (cur.status === 'rejected') {
      $('labelState').textContent = '已拒绝：未写标签';
    } else {
      $('labelState').textContent = '未接受（草稿仅保存状态，不写标签）';
    }
  }

  function renderInfo() {
    const box = $('infoBox');
    if (!cur) {
      box.innerHTML = '<div class="poly-empty">未选择图片</div>';
      return;
    }
    const flags = cur.flags || [];
    const f = cur.features || {};
    const hasFeat = FEAT_DEFS.some(([k]) => f[k] !== null && f[k] !== undefined);
    const featHtml = hasFeat ? FEAT_DEFS.map(([k, label, fn]) => {
      const v = f[k];
      if (v === null || v === undefined) {
        return `<div class="feat-item"><span class="k">${label}</span><span class="v">—</span></div>`;
      }
      const txt = typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : String(v);
      const cls = fn ? fn(v) : '';
      return `<div class="feat-item ${cls}"><span class="k">${label}</span><span class="v">${esc(txt)}</span></div>`;
    }).join('') : '';
    const stText = cur.status === 'accepted' ? '已接受' : cur.status === 'rejected' ? '已拒绝' : '待审';
    box.innerHTML = `
      <div class="info-row">
        <span class="info-file">${esc(splitOf(curKey()))} · ${esc(cur.file)}</span>
        <span class="pill pill-${cur.status}" id="infoPill">${stText}</span>
      </div>
      ${flags.length ? `<div class="flag-list">${flags.map(x => `<span class="flag-chip">${esc(x)}</span>`).join('')}</div>` : ''}
      ${hasFeat ? `<div class="feat-grid">${featHtml}</div>` : ''}
      ${cur.hint ? `<div class="hint-text">${esc(cur.hint)}</div>` : ''}
      ${cur.polys.length > 1 ? `<div class="multi-note">含 ${cur.polys.length} 个框：接受时全部写入标签（多缺陷）</div>` : ''}
      <textarea class="note" id="noteInput" placeholder="备注：拒绝原因 / 疑点">${esc(cur.note || '')}</textarea>
    `;
    const ta = document.getElementById('noteInput');
    if (ta) {
      ta.addEventListener('input', () => {
        if (!cur) return;
        cur.note = ta.value;
        saveDraft();
      });
    }
  }

  function renderPolyList() {
    const box = $('polyBox');
    if (!cur) { box.innerHTML = ''; return; }
    if (!cur.polys.length) {
      box.innerHTML = '<div class="panel-title"><span>候选框</span><span>0 个</span></div>' +
        '<div class="poly-empty">没有框。按 N 画普通框、按 R 画斜框，或按 X 拒绝。</div>';
      return;
    }
    const rows = cur.polys.map((p, i) => {
      const conf = p.conf === undefined || p.conf === null ? 1 : p.conf;
      let gm = null;
      try { gm = geomOfPoly(p.poly, cur.w, cur.h); } catch (e) { gm = null; }
      const ang = gm ? `${gm.angle.toFixed(1)}°` : '';
      return `<div class="poly-row ${i === sel ? 'selected' : ''}" data-i="${i}">
        <span class="poly-dot" style="background:${COLORS[p.cls]}"></span>
        <span class="poly-name">${p.cls} · ${CLASSES[p.cls]}</span>
        <span class="poly-meta">${ang} ${Math.round(conf * 100)}% ${esc(p.src || '')}</span>
      </div>`;
    }).join('');
    box.innerHTML = `<div class="panel-title"><span>候选框</span><span>${cur.polys.length} 个 · 0~5 改类</span></div>${rows}`;
    box.querySelectorAll('.poly-row').forEach(el => {
      el.addEventListener('click', () => {
        sel = parseInt(el.dataset.i, 10);
        renderPolyList();
        renderChrome();
        draw();
      });
    });
  }

  function renderAll() {
    renderFilters();
    renderChrome();
    renderInfo();
    renderPolyList();
  }

  function showEmpty() {
    cur = null; sel = -1; imgReady = false; editMode = false; drawMode = false;
    drawKind = 'rect'; slantPending = null;
    $('emptyHint').classList.remove('hidden');
    renderAll();
    draw();
  }

  function pickSel() {
    if (!cur || !cur.polys.length) return -1;
    const i = cur.polys.findIndex(p => p.cls !== 0);
    return i >= 0 ? i : 0;
  }

  // ---------------------------------------------------------------- actions
  async function openFile(name) {
    let item;
    try { item = await api('/api/item/' + encodeURIComponent(name)); }
    catch (e) { toast('加载失败：' + e.message, true); return; }

    $('emptyHint').classList.add('hidden');
    cur = item;
    if (!cur.id) cur.id = name;
    sel = pickSel();
    editMode = false; drawMode = false; drawKind = 'rect'; slantPending = null;
    imgReady = false;
    spaceDown = false;

    const myFile = name;
    img = new Image();
    img.onload = () => {
      if (!cur || curKey() !== myFile) return;
      imgReady = true;
      draw();
    };
    img.onerror = () => { if (cur && curKey() === myFile) toast('预览图加载失败', true); };
    img.src = '/preview/' + encodeURIComponent(name);

    view.fit = true;
    fitView();
    renderAll();
    draw();
  }

  async function doSave(file, payload) {
    try {
      const r = await api('/api/item/' + encodeURIComponent(file), payload);
      applySummary(file, r.item);
      if (cur && curKey() === file && !dragging) {
        cur.status = r.item.status;
        cur.updated_at = r.item.updated_at;
        cur.polys.forEach((p, i) => { if (r.item.polys[i]) p.poly = r.item.polys[i].poly; });
        draw();
      }
      recount();
      renderChrome();
      return r;
    } catch (err) {
      toast('保存失败：' + err.message, true);
      throw err;
    }
  }

  function saveDraft() {
    if (!cur) return;
    clearTimeout(saveTimer);
    const file = curKey();
    const payload = { action: 'save', polys: clone(cur.polys), note: cur.note || '' };
    saveTimer = setTimeout(() => {
      savePromise = doSave(file, payload).catch(() => {});
    }, 260);
  }

  async function postItem(action, extra) {
    const payload = Object.assign({ action, polys: clone(cur.polys), note: cur.note || '' }, extra || {});
    const r = await api('/api/item/' + encodeURIComponent(curKey()), payload);
    applySummary(curKey(), r.item);
    cur.polys = r.item.polys;
    cur.status = r.item.status;
    cur.updated_at = r.item.updated_at;
    cur.note = r.item.note;
    return r.item;
  }

  async function acceptCurrent() {
    if (!cur) return;
    if (!cur.polys.length) { toast('没有框：按 N/R 画框，或按 X 拒绝', true); return; }
    if (cur.polys.some(p => p.cls === 0) && cur.polys.length > 1) {
      toast('Normal_Coil 必须单独存在，请先删掉多余的缺陷框', true);
      return;
    }
    const snap = snapshot();
    clearTimeout(saveTimer);
    if (savePromise) await savePromise;
    try { await postItem('accept'); }
    catch (err) { toast('接受失败：' + err.message, true); return; }
    pushUndoObj(snap);
    toast('✓ 已接受，标签已写出到 labels_v2');
    nextAfterAction();
  }

  async function rejectCurrent() {
    if (!cur) return;
    const snap = snapshot();
    clearTimeout(saveTimer);
    if (savePromise) await savePromise;
    try { await postItem('reject'); }
    catch (err) { toast('拒绝失败：' + err.message, true); return; }
    pushUndoObj(snap);
    toast('已拒绝，未写标签');
    nextAfterAction();
  }

  async function resetCurrent() {
    if (!cur) return;
    const snap = snapshot();
    clearTimeout(saveTimer);
    if (savePromise) await savePromise;
    try {
      const r = await api('/api/item/' + encodeURIComponent(curKey()), { action: 'reset' });
      pushUndoObj(snap);
      applySummary(curKey(), r.item);
      cur = r.item;
      if (!cur.id) cur.id = snap.file;
      sel = pickSel();
      editMode = false; drawMode = false; drawKind = 'rect'; slantPending = null;
      renderAll();
      draw();
      toast('已重置为该图的旧标注草稿');
    } catch (err) { toast('重置失败：' + err.message, true); }
  }

  async function undo() {
    const snap = undoStack.pop();
    if (!snap) { toast('没有可撤销的操作'); return; }
    try {
      const r = await api('/api/undo', snap);
      applySummary(snap.file, r.item);
      rebuildQueue();
      recount();
      if (cur && curKey() === snap.file) {
        cur = r.item;
        if (!cur.id) cur.id = snap.file;
        sel = pickSel();
        editMode = false; drawMode = false; drawKind = 'rect'; slantPending = null;
        renderAll();
        draw();
      } else {
        await openFile(snap.file);
      }
      toast('已撤销');
    } catch (err) {
      undoStack.push(snap);
      toast('撤销失败：' + err.message, true);
    }
  }

  function nextAfterAction() {
    const acted = cur ? curKey() : null;
    const oldIdx = queue.indexOf(acted);
    rebuildQueue();
    recount();
    if (!queue.length) { showEmpty(); return; }
    let idx = queue.indexOf(acted);
    if (idx >= 0) idx = idx + 1; else idx = oldIdx;
    if (idx >= queue.length) {
      const p = queue.findIndex(f => S.items[f].status === 'pending');
      if (p >= 0) idx = p;
      else { idx = queue.length - 1; toast('已到当前队列末尾'); }
    }
    if (acted && queue[idx] === acted) {
      renderChrome();
      return;
    }
    openFile(queue[idx]);
  }

  function nav(d) {
    if (!queue.length || !cur) return;
    const i = queue.indexOf(curKey());
    let j = (i < 0) ? 0 : i + d;
    if (j < 0 || j >= queue.length) { toast(d < 0 ? '已是第一张' : '已是最后一张'); return; }
    openFile(queue[j]);
  }

  function setClass(n) {
    if (!cur || sel < 0 || !cur.polys[sel]) { toast('先点选框，再按 0~5 改类别'); return; }
    const before = JSON.stringify(cur.polys);
    if (n === 0) {
      if (cur.polys.length > 1) {
        pushUndo();
        cur.polys = [Object.assign({}, cur.polys[sel], { cls: 0 })];
        sel = 0;
        toast('正常图只能有一个框：已清除其余缺陷框');
      } else if (cur.polys[sel].cls !== 0) {
        pushUndo();
        cur.polys[sel].cls = 0;
      }
    } else {
      const hasOtherNormal = cur.polys.some((p, i) => i !== sel && p.cls === 0);
      if (cur.polys[sel].cls === n && !hasOtherNormal) return;
      pushUndo();
      const keep = cur.polys[sel];
      keep.cls = n;
      if (hasOtherNormal) {
        cur.polys = cur.polys.filter((p, i) => i === sel || p.cls !== 0);
        sel = cur.polys.indexOf(keep);
        toast('已设为缺陷类：自动移除 Normal_Coil 框（缺陷图不能含 normal）');
      }
    }
    if (JSON.stringify(cur.polys) !== before) {
      renderPolyList();
      renderInfo();
      renderChrome();
      draw();
      saveDraft();
    }
  }

  function deleteSelected() {
    if (!cur || sel < 0 || !cur.polys[sel]) { toast('没有选中的框'); return; }
    pushUndo();
    cur.polys.splice(sel, 1);
    sel = cur.polys.length ? Math.min(sel, cur.polys.length - 1) : -1;
    renderAll();
    draw();
    saveDraft();
    toast('已删除选中框');
  }

  function clearCurrent() {
    if (!cur) return;
    if (!cur.polys.length) { toast('本图没有框'); return; }
    const snap = snapshot();
    clearTimeout(saveTimer);
    pushUndoObj(snap);
    cur.polys = [];
    sel = -1;
    editMode = false; drawMode = false; drawKind = 'rect'; slantPending = null;
    renderAll();
    draw();
    saveDraft();
    toast('已清空本图全部框（U 可撤销）');
  }

  function toggleEdit() {
    if (!cur) return;
    editMode = !editMode;
    if (editMode) { drawMode = false; drawKind = 'rect'; slantPending = null; }
    renderChrome();
    canvas.style.cursor = editMode ? 'move' : 'default';
    draw();
    if (editMode) toast('编辑模式：拖角点缩放（保持矩形）· 拖框体平移 · 拖 ↻ 手柄旋转（Shift 15°吸附）');
  }

  function toggleDraw(kind) {
    if (!cur) return;
    kind = kind || 'rect';
    if (drawMode && drawKind === kind && !slantPending) {
      drawMode = false; drawKind = 'rect'; slantPending = null;
    } else {
      drawMode = true; drawKind = kind; editMode = false; slantPending = null;
    }
    renderChrome();
    updateCursor(lastMouse[0], lastMouse[1]);
    draw();
    if (drawMode) {
      toast(kind === 'obb'
        ? '斜框：拖一条边定方向/长度 → 松开移动鼠标定宽 → 再点一下完成（Esc 取消）'
        : '画框：在图上拖拽画普通矩形（画完退出）');
    }
  }

  function rotateSelected(stepDeg) {
    if (!cur || sel < 0 || !cur.polys[sel]) { toast('先点选框再旋转（[ / ]）'); return; }
    const fr = frameOfPoly(cur.polys[sel].poly, cur.w, cur.h);
    const rad = stepDeg * Math.PI / 180;
    const cs = Math.cos(rad), sn = Math.sin(rad);
    const corners = frameCornersPx(fr).map(([px, py]) => [
      fr.cx + (px - fr.cx) * cs - (py - fr.cy) * sn,
      fr.cy + (px - fr.cx) * sn + (py - fr.cy) * cs
    ]);
    const norm = polyFromPx(corners, cur.w, cur.h, false);
    if (!withinImage(norm)) { toast('旋转后超出画面，无法继续', true); return; }
    pushUndo();
    cur.polys[sel].poly = norm.map(([nx, ny]) => [clamp01(nx), clamp01(ny)]);
    renderPolyList();
    draw();
    saveDraft();
  }

  function commitSlant() {
    if (!cur || !slantPending) return;
    const g = slantGeom(slantPending.a, slantPending.b, slantPending.last, cur.w, cur.h);
    if (!g || g.L < 8) {
      slantPending = null;
      toast('斜框长度太小，请重新拖一条边', true);
      renderChrome();
      draw();
      return;
    }
    if (Math.abs(g.w) < 4) {
      toast('宽度太小：移动鼠标拉出宽度后再点一下', true);
      return;
    }
    const poly = g.corners.map(([px, py]) => [clamp01(px / cur.w), clamp01(py / cur.h)]);
    pushUndo();
    cur.polys.push({ cls: 0, poly, src: 'manual_rot', conf: 1.0 });
    sel = cur.polys.length - 1;
    slantPending = null;
    drawMode = false; drawKind = 'rect';
    renderAll();
    draw();
    saveDraft();
    toast('已新建斜框（0 Normal_Coil），按 0~5 改类别');
  }

  // ---------------------------------------------------------------- mouse
  function canvasPos(e) {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  function updateCursor(x, y) {
    if (!cur) { canvas.style.cursor = 'default'; return; }
    if (slantPending) { canvas.style.cursor = 'crosshair'; return; }
    if (drawMode) { canvas.style.cursor = 'crosshair'; return; }
    if (spaceDown) { canvas.style.cursor = 'grab'; return; }
    if (editMode && sel >= 0 && cur.polys[sel]) {
      const rh = rotHandleInfo();
      if (rh && Math.hypot(rh.s[0] - x, rh.s[1] - y) <= 12) { canvas.style.cursor = 'grab'; return; }
      const poly = cur.polys[sel].poly;
      for (let vi = 0; vi < 4; vi++) {
        const [vx, vy] = toScreen(poly[vi][0], poly[vi][1]);
        if (Math.hypot(vx - x, vy - y) <= 11) { canvas.style.cursor = 'pointer'; return; }
      }
      if (pointInPoly(x, y, poly)) { canvas.style.cursor = 'move'; return; }
    }
    canvas.style.cursor = 'default';
  }

  canvas.addEventListener('mousedown', e => {
    if (!cur || !imgReady) return;
    const [x, y] = canvasPos(e);
    lastMouse = [x, y];
    if (e.button === 1 || (e.button === 0 && spaceDown)) {
      e.preventDefault();
      dragging = { type: 'pan', lastX: x, lastY: y };
      canvas.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;

    if (slantPending) {
      e.preventDefault();
      commitSlant();
      return;
    }

    if (drawMode) {
      if (drawKind === 'obb') {
        const [nx, ny] = toNorm(x, y);
        const p = [clamp01(nx), clamp01(ny)];
        dragging = { type: 'slant', a: p, b: p.slice(), lastX: x, lastY: y };
      } else {
        dragging = { type: 'draw', x0: x, y0: y, x1: x, y1: y };
      }
      return;
    }

    if (editMode && sel >= 0 && cur.polys[sel]) {
      const poly = cur.polys[sel].poly;
      const rh = rotHandleInfo();
      if (rh && Math.hypot(rh.s[0] - x, rh.s[1] - y) <= 12) {
        const fr = rh.fr;
        const centerScreen = pxToScreen(fr.cx, fr.cy);
        dragging = {
          type: 'rotate', fr, centerScreen,
          phi0: Math.atan2(y - centerScreen[1], x - centerScreen[0]),
          snap: snapshot()
        };
        e.preventDefault();
        return;
      }
      for (let vi = 0; vi < 4; vi++) {
        const [vx, vy] = toScreen(poly[vi][0], poly[vi][1]);
        if (Math.hypot(vx - x, vy - y) <= 11) {
          const fr = frameOfPoly(poly, cur.w, cur.h);
          const [px, py] = [poly[vi][0] * cur.w, poly[vi][1] * cur.h];
          const du = (px - fr.cx) * fr.ux + (py - fr.cy) * fr.uy;
          const dv = (px - fr.cx) * fr.vx + (py - fr.cy) * fr.vy;
          dragging = {
            type: 'corner', vi, fr,
            su: du >= 0 ? 1 : -1,
            sv: dv >= 0 ? 1 : -1,
            snap: snapshot()
          };
          e.preventDefault();
          return;
        }
      }
      if (pointInPoly(x, y, poly)) {
        dragging = {
          type: 'body', startX: x, startY: y,
          orig: poly.map(p => [p[0], p[1]]),
          snap: snapshot()
        };
        e.preventDefault();
        return;
      }
    }

    let hit = -1;
    for (let i = cur.polys.length - 1; i >= 0; i--) {
      if (pointInPoly(x, y, cur.polys[i].poly)) { hit = i; break; }
    }
    if (hit >= 0) {
      if (hit !== sel) {
        sel = hit;
        renderPolyList();
        renderChrome();
        draw();
      }
    } else {
      dragging = { type: 'pan', lastX: x, lastY: y };
      canvas.style.cursor = 'grabbing';
    }
  });

  canvas.addEventListener('mousemove', e => {
    const [x, y] = canvasPos(e);
    lastMouse = [x, y];
    if (!dragging) {
      if (slantPending) {
        const [nx, ny] = toNorm(x, y);
        slantPending.last = [clamp01(nx), clamp01(ny)];
        draw();
      }
      updateCursor(x, y);
      return;
    }
    if (dragging.type === 'pan') {
      view.ox += x - dragging.lastX;
      view.oy += y - dragging.lastY;
      dragging.lastX = x;
      dragging.lastY = y;
      view.fit = false;
      draw();
    } else if (dragging.type === 'draw') {
      dragging.x1 = x;
      dragging.y1 = y;
      draw();
    } else if (dragging.type === 'slant') {
      const [nx, ny] = toNorm(x, y);
      dragging.b = [clamp01(nx), clamp01(ny)];
      dragging.lastX = x;
      dragging.lastY = y;
      draw();
    } else if (dragging.type === 'rotate') {
      const d = dragging;
      const phi = Math.atan2(y - d.centerScreen[1], x - d.centerScreen[0]);
      let delta = (phi - d.phi0) * 180 / Math.PI;
      if (e.shiftKey) {
        delta = Math.round((d.fr.angleDeg + delta) / 15) * 15 - d.fr.angleDeg;
      }
      const rad = delta * Math.PI / 180;
      const cs = Math.cos(rad), sn = Math.sin(rad);
      const corners = frameCornersPx(d.fr).map(([px, py]) => [
        d.fr.cx + (px - d.fr.cx) * cs - (py - d.fr.cy) * sn,
        d.fr.cy + (px - d.fr.cx) * sn + (py - d.fr.cy) * cs
      ]);
      const norm = polyFromPx(corners, cur.w, cur.h, false);
      if (withinImage(norm)) {
        cur.polys[sel].poly = norm.map(([nx, ny]) => [clamp01(nx), clamp01(ny)]);
        draw();
      }
    } else if (dragging.type === 'corner') {
      const d = dragging;
      const [Px, Py] = screenToPx(x, y);
      const fr = d.fr;
      const anchor = [
        fr.cx - d.su * fr.a * fr.ux - d.sv * fr.b * fr.vx,
        fr.cy - d.su * fr.a * fr.uy - d.sv * fr.b * fr.vy
      ];
      const dx = Px - anchor[0], dy = Py - anchor[1];
      const du = d.su * (dx * fr.ux + dy * fr.uy);
      const dv = d.sv * (dx * fr.vx + dy * fr.vy);
      const na = Math.max(3, du / 2);
      const nb = Math.max(3, dv / 2);
      const ncx = anchor[0] + d.su * na * fr.ux + d.sv * nb * fr.vx;
      const ncy = anchor[1] + d.su * na * fr.uy + d.sv * nb * fr.vy;
      const corners = CORNER_SIGNS.map(([sa, sb]) => [
        ncx + sa * na * fr.ux + sb * nb * fr.vx,
        ncy + sa * na * fr.uy + sb * nb * fr.vy
      ]);
      cur.polys[sel].poly = polyFromPx(corners, cur.w, cur.h, true);
      draw();
    } else if (dragging.type === 'body') {
      const d = dragging;
      const dx = (x - d.startX) / view.scale;
      const dy = (y - d.startY) / view.scale;
      const origPx = d.orig.map(([nx, ny]) => [nx * cur.w, ny * cur.h]);
      const minx = Math.min(...origPx.map(p => p[0])), maxx = Math.max(...origPx.map(p => p[0]));
      const miny = Math.min(...origPx.map(p => p[1])), maxy = Math.max(...origPx.map(p => p[1]));
      const cdx = Math.max(-minx, Math.min(cur.w - maxx, dx));
      const cdy = Math.max(-miny, Math.min(cur.h - maxy, dy));
      cur.polys[sel].poly = d.orig.map(([nx, ny]) => [
        clamp01((nx * cur.w + cdx) / cur.w),
        clamp01((ny * cur.h + cdy) / cur.h)
      ]);
      draw();
    }
  });

  window.addEventListener('mouseup', e => {
    if (!dragging) return;
    const d = dragging;
    dragging = null;
    canvas.style.cursor = '';

    if (d.type === 'pan') return;

    if (d.type === 'draw') {
      const [x, y] = (e && e.clientX !== undefined) ? canvasPos(e) : [d.x1, d.y1];
      const x0 = Math.min(d.x0, x), x1 = Math.max(d.x0, x);
      const y0 = Math.min(d.y0, y), y1 = Math.max(d.y0, y);
      if (x1 - x0 < 8 || y1 - y0 < 8) {
        toast('拖拽范围太小，继续画框');
        draw();
        return;
      }
      const [nx0, ny0] = toNorm(x0, y0), [nx1, ny1] = toNorm(x1, y1);
      const a = clamp01(nx0), b = clamp01(ny0), c = clamp01(nx1), dd = clamp01(ny1);
      drawMode = false; drawKind = 'rect';
      if (c - a > 0.004 && dd - b > 0.004) {
        pushUndo();
        cur.polys.push({
          cls: 0,
          poly: [[a, b], [c, b], [c, dd], [a, dd]],
          src: 'manual',
          conf: 1.0
        });
        sel = cur.polys.length - 1;
        renderAll();
        draw();
        saveDraft();
        toast('已新建框（0 Normal_Coil），按 0~5 改类别');
      } else {
        renderChrome();
        draw();
      }
      return;
    }

    if (d.type === 'slant') {
      const [x, y] = (e && e.clientX !== undefined) ? canvasPos(e) : [d.lastX, d.lastY];
      const [nx, ny] = toNorm(x, y);
      const nb = [clamp01(nx), clamp01(ny)];
      const dx = (nb[0] - d.a[0]) * cur.w, dy = (nb[1] - d.a[1]) * cur.h;
      if (Math.hypot(dx, dy) < 8) {
        toast('拖拽太短：按住拖出斜框的一条边（方向=倾斜角）');
        draw();
        return;
      }
      d.b = nb;
      slantPending = { a: d.a, b: d.b, last: nb };
      canvas.style.cursor = 'crosshair';
      draw();
      toast('已定方向和长度：移动鼠标拉出宽度，再点一下完成（Esc 取消）');
      return;
    }

    if (d.type === 'corner' || d.type === 'body' || d.type === 'rotate') {
      if (JSON.stringify(cur.polys) !== JSON.stringify(d.snap.polys)) {
        pushUndoObj(d.snap);
        saveDraft();
      }
      return;
    }
  });

  canvas.addEventListener('wheel', e => {
    if (!cur || !imgReady) return;
    e.preventDefault();
    const [x, y] = canvasPos(e);
    zoomAt(x, y, e.deltaY < 0 ? 1.12 : 1 / 1.12);
  }, { passive: false });

  canvas.addEventListener('contextmenu', e => e.preventDefault());

  // ---------------------------------------------------------------- keyboard
  window.addEventListener('keydown', e => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'TEXTAREA' || tag === 'INPUT') {
      if (e.key === 'Escape') e.target.blur();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === ' ') {
      e.preventDefault();
      spaceDown = true;
      if (cur) canvas.style.cursor = 'grab';
      return;
    }
    const k = e.key;
    if (k === 'Enter') { e.preventDefault(); acceptCurrent(); }
    else if (k === 'x' || k === 'X') { e.preventDefault(); rejectCurrent(); }
    else if (k === 'ArrowLeft' || k === 'a' || k === 'A') { e.preventDefault(); nav(-1); }
    else if (k === 'ArrowRight' || k === 'd' || k === 'D') { e.preventDefault(); nav(1); }
    else if (k >= '0' && k <= '5') { e.preventDefault(); setClass(parseInt(k, 10)); }
    else if (k === 'e' || k === 'E') { e.preventDefault(); toggleEdit(); }
    else if (k === 'n' || k === 'N') { e.preventDefault(); toggleDraw('rect'); }
    else if (k === 'r' || k === 'R') { e.preventDefault(); toggleDraw('obb'); }
    else if (k === 'c' || k === 'C') { e.preventDefault(); clearCurrent(); }
    else if (k === 'Delete') { e.preventDefault(); deleteSelected(); }
    else if (k === 'u' || k === 'U') { e.preventDefault(); undo(); }
    else if (k === '[' || k === '{') { e.preventDefault(); rotateSelected(e.shiftKey ? -0.2 : -1); }
    else if (k === ']' || k === '}') { e.preventDefault(); rotateSelected(e.shiftKey ? 0.2 : 1); }
    else if (k === 'Escape') {
      if (dragging) {
        if (dragging.snap && cur) {
          cur.polys = clone(dragging.snap.polys);
          saveDraft();
        }
        dragging = null;
        canvas.style.cursor = '';
        draw();
      }
      if (slantPending) {
        slantPending = null;
        toast('已取消斜框');
        draw();
      }
      if (drawMode || editMode) {
        drawMode = false; editMode = false; drawKind = 'rect'; slantPending = null;
        renderChrome();
        draw();
      }
    }
  });

  window.addEventListener('keyup', e => {
    if (e.key === ' ') {
      spaceDown = false;
      if (cur) canvas.style.cursor = 'default';
    }
  });

  window.addEventListener('blur', () => { spaceDown = false; });

  // ---------------------------------------------------------------- wiring
  function bindUI() {
    $('btnAccept').addEventListener('click', () => acceptCurrent());
    $('btnReject').addEventListener('click', () => rejectCurrent());
    $('btnEdit').addEventListener('click', () => toggleEdit());
    $('btnAdd').addEventListener('click', () => toggleDraw('rect'));
    const btnAddRot = $('btnAddRot');
    if (btnAddRot) btnAddRot.addEventListener('click', () => toggleDraw('obb'));
    $('btnDel').addEventListener('click', () => deleteSelected());
    const btnClear = $('btnClear');
    if (btnClear) btnClear.addEventListener('click', () => clearCurrent());
    $('btnUndo').addEventListener('click', () => undo());
    $('btnReset').addEventListener('click', () => resetCurrent());
    $('btnZoomIn').addEventListener('click', () => zoomCenter(1.2));
    $('btnZoomOut').addEventListener('click', () => zoomCenter(1 / 1.2));
    $('btnFit').addEventListener('click', () => { fitView(); draw(); });
    $('btnRewrite').addEventListener('click', async () => {
      try {
        const r = await api('/api/rewrite-labels', {});
        await refreshState();
        rebuildQueue();
        renderChrome();
        toast(`已写出 ${r.written} 个标签，清理 ${r.removed} 个残留`);
      } catch (e) { toast('重写失败：' + e.message, true); }
    });
    $('badgeEdit').addEventListener('click', () => toggleEdit());
    $('badgeDraw').addEventListener('click', () => toggleDraw(drawKind));

    document.addEventListener('click', e => {
      const b = e.target.closest && e.target.closest('button');
      if (b) b.blur();
    });

    window.addEventListener('resize', () => {
      dpr = window.devicePixelRatio || 1;
      if (cur && view.fit) fitView();
      draw();
    });
  }

  // ---------------------------------------------------------------- boot
  async function init() {
    bindUI();
    try {
      await refreshState();
    } catch (e) {
      toast('无法读取状态：' + e.message, true);
      return;
    }
    recount();
    rebuildQueue();
    renderAll();
    if (queue.length) openFile(queue[0]);
    else showEmpty();
  }

  init();
})();
