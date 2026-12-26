#!/usr/bin/env python3
"""Step 5 晋级门槛评估：同口径多边形 mAP、去模板 83 张配对 bootstrap、类别崩盘与 4 类召回。

用法：
  python compare_gate.py --base BASE.npz --cand CAND.npz [--samples 2000] [--seed 17]
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
TEMPLATE17 = json.loads((ROOT / "runs/obb_v6/template17.json").read_text())


def load_eval():
    spec = importlib.util.spec_from_file_location("poly_eval", ROOT / "runs/obb_v4/polygon_eval/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bootstrap_delta(scorers, mask, samples, seed):
    n = len(scorers[0].targets)
    ids = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    deltas = []
    skipped = 0
    for _ in range(samples):
        drawn = rng.choice(ids, size=len(ids), replace=True)
        counts = np.bincount(drawn, minlength=n)
        left = scorers[0].ap(counts)
        right = scorers[1].ap(counts)
        if left is None or right is None:
            skipped += 1
            continue
        deltas.append(float((right - left).mean()))
    return (np.percentile(deltas, [2.5, 97.5]).tolist(), len(deltas), skipped)


def recall_at(archive, conf=0.05):
    out = {}
    for cls in range(len(archive["targets"][0])):
        sel = (archive["cls"] == cls) & (archive["score"] >= conf)
        tp = int(archive["hit"][sel][:, 0].sum()) if sel.any() else 0
        gt = int(archive["targets"][:, cls].sum())
        out[cls] = {"tp": tp, "gt": gt, "recall": tp / gt if gt else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    ev = load_eval()
    base = np.load(a.base)
    cand = np.load(a.cand)
    assert np.array_equal(base["files"], cand["files"]), "files mismatch"
    assert np.array_equal(base["targets"], cand["targets"]), "targets mismatch (labels dir different?)"
    scorers = [ev.Scorer(base), ev.Scorer(cand)]
    n = len(base["files"])
    ones = np.ones(n, dtype=np.int64)
    template_mask = np.array([f in TEMPLATE17 for f in base["files"]], bool)
    mask83 = ~template_mask
    ap_base, ap_cand = (s.ap(ones) for s in scorers)
    rep_base, rep_cand = ev.report(ap_base), ev.report(ap_cand)
    ci_all, used_all, skip_all = bootstrap_delta(scorers, np.ones(n, bool), a.samples, a.seed)
    ci_83, used_83, skip_83 = bootstrap_delta(scorers, mask83, a.samples, a.seed)
    delta_all = float((ap_cand - ap_base).mean())
    delta_83 = float(((ap_cand - ap_base).mean(axis=1) * 1).mean())  # placeholder replaced below
    # 83 子集点估计
    ap_base83, ap_cand83 = (s.ap(mask83.astype(np.int64)) for s in scorers)
    delta_83 = float((ap_cand83 - ap_base83).mean())
    rec_b, rec_c = recall_at(base), recall_at(cand)
    per_class = {}
    for cls, nm in enumerate(ev.NAMES):
        per_class[nm] = {
            "base_AP50": float(ap_base[cls, 0]), "cand_AP50": float(ap_cand[cls, 0]),
            "base_AP50_95": float(ap_base[cls].mean()), "cand_AP50_95": float(ap_cand[cls].mean()),
            "delta_AP50_95": float(ap_cand[cls].mean() - ap_base[cls].mean()),
            "base_recall_005": rec_b[cls], "cand_recall_005": rec_c[cls],
        }
    gates = {
        "gate1_overall_ci_not_cross_0_and_gain_ge_2pp": bool(
            (ci_all[0] > 0 or ci_all[1] < 0) and delta_all >= 0.02),
        "gate2_no_template83_ci_not_cross_0": bool(ci_83[0] > 0 or ci_83[1] < 0) and delta_83 > 0,
        "gate3a_Normal_ge_99pct": per_class["Normal_Coil"]["cand_AP50_95"] >= 0.99,
        "gate3b_Coil_missing_ge_97pct": per_class["Coil_missing"]["cand_AP50_95"] >= 0.97,
        "gate3c_cls234_drop_le_1.5pp": all(
            per_class[k]["delta_AP50_95"] >= -0.015 for k in
            ("Left_Pad_Stray_Copper", "Right_Pad_Stray_Copper", "Coil_Stray_Copper")),
        "gate4_cls4_recall_improved": rec_c[4]["tp"] > rec_b[4]["tp"],
    }
    result = {
        "base": {"mAP50_95": rep_base["polygon_mAP50_95"], "mAP50": rep_base["polygon_mAP50"],
                 "classes": rep_base["classes"]},
        "cand": {"mAP50_95": rep_cand["polygon_mAP50_95"], "mAP50": rep_cand["polygon_mAP50"],
                 "classes": rep_cand["classes"]},
        "delta_all_mAP50_95": delta_all, "delta_all_95ci": ci_all,
        "bootstrap_all": {"used": used_all, "skipped": skip_all},
        "delta_no_template83_mAP50_95": delta_83, "delta_no_template83_95ci": ci_83,
        "bootstrap_83": {"used": used_83, "skipped": skip_83},
        "per_class": per_class, "gates": gates,
        "all_gates_pass": all(gates.values()),
    }
    if a.out:
        a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("delta_all_mAP50_95", "delta_all_95ci", "delta_no_template83_mAP50_95",
                       "delta_no_template83_95ci", "gates", "all_gates_pass")},
                     ensure_ascii=False, indent=2))
    for nm, d in per_class.items():
        print(f"{nm}: {d['base_AP50_95']*100:.2f} -> {d['cand_AP50_95']*100:.2f} "
              f"({d['delta_AP50_95']*100:+.2f}pp), recall {d['base_recall_005']['tp']}/{d['base_recall_005']['gt']}"
              f" -> {d['cand_recall_005']['tp']}/{d['cand_recall_005']['gt']}")


if __name__ == "__main__":
    main()
