"""Parallel ONNX export, format check, full ONNX polygon eval and zip packaging for top candidates."""
import sys, json, subprocess, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

def run_one(args):
    tag, weights = args
    out = ROOT / 'submission_final' / tag
    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(HERE / 'export_and_verify.py'),
                        '--weights', weights, '--out', str(out)],
                       capture_output=True, text=True, cwd=str(ROOT))
    (out).mkdir(parents=True, exist_ok=True)
    (out / 'run.log').write_text(r.stdout + '\n' + r.stderr)
    if r.returncode != 0:
        return tag, {'error': (r.stdout + r.stderr)[-1500:]}
    v = json.loads((out / 'verification.json').read_text())
    return tag, v

if __name__ == '__main__':
    t0 = time.time()
    # read latest best files
    cands = [
        ('cand1_soup51_99', str(HERE / 'b2_best_overall.pt')),
        ('cand2_uniform6_51_96', str(HERE / 'b2_best_pure.pt')),
        ('cand3_night_champ_51_88', str(ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt')),
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for tag, v in ex.map(run_one, cands):
            results[tag] = v
            if 'error' in v:
                print(tag, 'ERROR:', v['error'], flush=True)
            else:
                val = v['validation']
                print(tag, f"mAP50-95={val['polygon_mAP50_95']*100:.4f}%",
                      "classes=", {k: round(x['AP50_95']*100, 2) for k, x in val['classes'].items()},
                      "blocks_diff=", [round(x['diff']*100, 2) for x in v['block_stability_vs_lowlr_soup05']], flush=True)
    (HERE / 'final_verification_summary.json').write_text(json.dumps(results, indent=2))
    print(f"ALL DONE in {time.time()-t0:.1f}s", flush=True)
