"""Build soups from batch2 runs on CPU (host user wxx)."""
import sys, json
from pathlib import Path
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
from build_soups_cpu import soup_of

S = ROOT / 'runs/research_methods/soups'
manifest = json.loads((S / 'manifest.json').read_text())
u6 = ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'

for tag, name in [('kdA', 'kd_n2_s18'), ('kdB', 'kd_s2_pure'), ('plC', 'plain_pcopy_lr3')]:
    lb = json.loads((ROOT / f'runs/research_methods/runs/{name}/polygon_leaderboard.json').read_text())
    top4 = [Path(r['weight']) for r in lb[:4]]
    print(tag, 'top4 mAP:', [round(r['map50_95']*100, 3) for r in lb[:4]], 'top4 cls:', [[round(x*100,1) for x in r['class_ap']] for r in lb[:2]])
    manifest[f'{tag}_s4'] = soup_of(top4, S / f'{tag}_top4_soup.pt')
    manifest[f'{tag}_u6half'] = soup_of([top4[0], u6], S / f'{tag}_best_u6half.pt')
    manifest[f'{tag}_s4u6'] = soup_of([top4[0], top4[1], top4[2], top4[3], u6, u6, u6, u6], S / f'{tag}_top4_u6_4_4.pt')

(S / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print('soups written')
