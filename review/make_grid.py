"""把 val 100 张候选框效果拼成总览图（每页 25 张，5x5）。
用法: .venv/bin/python review/make_grid.py [split]
输出: review/val_100_grid_p1..4.jpg
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'val'
CAND = json.load(open(ROOT / 'candidates' / f'{SPLIT}_candidates.json'))
ITEMS = CAND['items'] if isinstance(CAND, dict) else CAND

CLASSES = ['Normal_Coil', 'Coil_displacement', 'Left_Pad_Stray_Copper',
           'Right_Pad_Stray_Copper', 'Coil_Stray_Copper', 'Coil_missing']
SHORT = ['normal', 'displ', 'Lpad', 'Rpad', 'stray', 'miss']
COLORS = ['#22c55e', '#eab308', '#0ea5e9', '#ec4899', '#a855f7', '#f97316']

COLS, ROWS = 5, 5
CELL = 420
CAP = 26


def font(sz):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def key(it):
    cls = tuple(sorted({c['cls'] for c in it['candidates']}))
    # 多框/非 normal 排前，normal 垫底；同类按文件名
    return (0 if cls != (0,) else 1, cls, it['file'])


def draw_cell(it, fnt):
    name = it['file']
    prev = ROOT / 'data' / 'preview_jpg' / SPLIT / (name + '.jpg')
    img = Image.open(prev).convert('RGB')
    w, h = img.size
    img = img.resize((CELL, CELL), Image.LANCZOS)
    canvas = Image.new('RGB', (CELL, CELL + CAP), '#ffffff')
    canvas.paste(img, (0, CAP))
    d = ImageDraw.Draw(canvas)
    for c in it['candidates']:
        col = COLORS[c['cls']]
        pts = [(x * CELL, CAP + y * CELL) for x, y in c['poly']]
        d.line(pts + [pts[0]], fill=col, width=3)
    # 顶部说明条
    cls = sorted({c['cls'] for c in it['candidates']})
    txt = ' + '.join(f'{k}:{SHORT[k]}' for k in cls)
    d.rectangle([0, 0, CELL, CAP], fill='#f1f5f9')
    d.text((4, 4), txt, fill='#0f172a', font=fnt)
    d.text((CELL - 4 - d.textlength(name.replace('.bmp.bmp', ''), font=fnt), 4),
           name.replace('.bmp.bmp', ''), fill='#334155', font=fnt)
    return canvas


def main():
    items = ITEMS['items'] if isinstance(ITEMS, dict) else ITEMS
    if isinstance(items, dict):
        items = list(items.values())
    items = sorted(items, key=key)
    fnt = font(15)
    per = COLS * ROWS
    pages = (len(items) + per - 1) // per
    for p in range(pages):
        chunk = items[p * per:(p + 1) * per]
        g = Image.new('RGB', (COLS * CELL, ROWS * (CELL + CAP)), '#ffffff')
        for i, it in enumerate(chunk):
            r, c = divmod(i, COLS)
            g.paste(draw_cell(it, fnt), (c * CELL, r * (CELL + CAP)))
        out = ROOT / 'review' / f'{SPLIT}_{len(items)}_grid_p{p + 1}.jpg'
        g.save(out, quality=88)
        print(out, g.size)


if __name__ == '__main__':
    main()
