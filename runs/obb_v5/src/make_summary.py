"""Collect stage-2 deliverables: training budgets, point metrics and paired comparisons."""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, V5, load_v4_eval
from extended_metrics import metrics_for

import numpy as np

EV = load_v4_eval()
EVAL = V5 / "eval"
EXPS = ["e0_seed83", "e1_seed83", "e2_seed83", "e1_seed84", "e2_seed84"]
PAIRS = [
    ("v4", "e0_seed83"), ("v4", "e1_seed83"), ("v4", "e2_seed83"),
    ("e0_seed83", "e1_seed83"), ("e1_seed83", "e2_seed83"), ("e0_seed83", "e2_seed83"),
    ("v4", "e1_seed84"), ("v4", "e2_seed84"), ("e1_seed84", "e2_seed84"),
]


def point_metrics(npz_path):
    a = np.load(npz_path)
    sc = EV.Scorer(a)
    n = len(a["files"])
    ap = sc.ap(np.ones(n, dtype=np.int64))
    tp = np.zeros((n, 6))
    for cls in range(6):
        sel = (a["cls"] == cls) & (a["score"] >= 0.05)
        if sel.any():
            np.add.at(tp[:, cls], a["image"][sel], a["hit"][sel][:, 0].astype(float))
    gt = a["targets"].astype(float)
    out = {
        "polygon_mAP50": float(ap[:, 0].mean()),
        "polygon_mAP50_95": float(ap.mean()),
        "polygon_AP75": float(ap[:, 5].mean()),
        "five_defect_mean_AP50_95": float(ap[1:].mean()),
        "five_defect_mean_recall_conf005": float((tp.sum(0) / gt.sum(0))[1:].mean()),
        "classes": {},
        "files": n,
    }
    for i, name in enumerate(NAMES):
        out["classes"][name] = {
            "AP50": float(ap[i, 0]), "AP50_95": float(ap[i].mean()), "AP75": float(ap[i, 5]),
            "recall_conf005_iou05_TP": int(round(tp[:, i].sum())),
            "recall_conf005_iou05_GT": int(round(gt[:, i].sum())),
            "recall_conf005_iou05": float(tp[:, i].sum() / max(gt[:, i].sum(), 1)),
        }
    return out


def main():
    summary = {"stage": "stage2 (E0/E1/E2) + stage 5 evaluation/export verification",
               "timestamp": "2026-12-24 GMT+8", "base": "runs/obb_v4/native/train/weights/last.pt",
               "base_sha256": hashlib.sha256(Path("runs/obb_v4/native/train/weights/last.pt").read_bytes()).hexdigest(),
               "rules": {"conf": 0.001, "iou": 0.7, "max_det": 300, "imgsz": 640, "batch": 1,
                         "metric": "polygon convex-hull AP50-95, 101-point interpolation",
                         "recall_diagnostic": "conf>=0.05, polygon IoU>=0.50, matched TP/GT",
                         "bootstrap": {"resamples": 2000, "seed": 17, "unit": "image, paired"},
                         "prob_iou_reported": False},
               "models": {}, "budgets": {}, "comparisons": {},
               "lists": {}, "error_cases": None, "export_check": {}, "notes": {}}

    for name, path in [("v4", EVAL / "v4.npz")] + [(e, EVAL / f"{e}.npz") for e in EXPS]:
        summary["models"][name] = point_metrics(path)

    for e in EXPS:
        b = json.loads((V5 / e / "train_budget.json").read_text())
        summary["budgets"][e] = {
            "seed": b["seed"], "epochs": b["epochs"], "samples_per_epoch": b["samples_per_epoch"],
            "total_sample_positions": b["total_sample_positions"], "batch": b["batch"],
            "nbs": b["nbs"], "batches_per_epoch": b["batches_per_epoch"],
            "total_batches": b["total_batches"], "optimizer_updates": b["optimizer_updates_counted"],
            "epoch_wall_seconds": b["epoch_wall_seconds"], "train_seconds": b["train_seconds"],
            "device": b["device"], "threads": b["threads"], "amp": b["amp"], "val": b["val"],
            "start_sha256": b["start_sha256"], "last_pt_sha256": b["last_pt_sha256"],
            "labels_sha256": b["labels_sha256"], "list_sha256": b["list_sha256"],
            "args_yaml_sha256": hashlib.sha256((V5 / e / "args.yaml").read_bytes()).hexdigest(),
            "dataloader_ok": json.loads((V5 / e / "dataloader_check.json").read_text())["ok"],
        }

    for base, cand in PAIRS:
        key = f"{cand}_vs_{base}"
        comp = json.loads((EVAL / f"{key}.json").read_text())
        ext = json.loads((EVAL / f"extended_{key}.json").read_text())
        summary["comparisons"][key] = {
            "compare_json": f"runs/obb_v5/eval/{key}.json",
            "extended_json": f"runs/obb_v5/eval/extended_{key}.json",
            "baseline_mAP50_95": comp["baseline"]["polygon_mAP50_95"],
            "candidate_mAP50_95": comp["candidate"]["polygon_mAP50_95"],
            "delta_mAP50_95": comp["polygon_mAP50_95_delta"],
            "delta_mAP50_95_ci95": comp["paired_image_bootstrap_95pct"],
            "delta_mAP50": comp["candidate"]["polygon_mAP50"] - comp["baseline"]["polygon_mAP50"],
            "five_defect_mean_delta_AP50_95": ext["paired_bootstrap"]["five_defect_mean_AP50_95_delta"],
            "five_defect_mean_delta_ci95": ext["paired_bootstrap"]["five_defect_mean_AP50_95_delta_ci95"],
            "AP75_delta": ext["paired_bootstrap"]["AP75_delta"],
            "AP75_delta_ci95": ext["paired_bootstrap"]["AP75_delta_ci95"],
            "five_defect_recall_delta": ext["paired_bootstrap"]["five_defect_mean_recall_delta"],
            "five_defect_recall_delta_ci95": ext["paired_bootstrap"]["five_defect_mean_recall_delta_ci95"],
            "class_AP50_95_delta": ext["paired_bootstrap"]["class_AP50_95_delta"],
            "class_AP50_95_delta_ci95": ext["paired_bootstrap"]["class_AP50_95_delta_ci95"],
            "class_AP50_delta": {k: comp["candidate"]["classes"][k]["AP50"] - comp["baseline"]["classes"][k]["AP50"]
                                 for k in NAMES},
            "class_recall_TP_GT": {
                "baseline": ext["paired_bootstrap"]["class_recall_baseline_TP_GT"],
                "candidate": ext["paired_bootstrap"]["class_recall_candidate_TP_GT"],
            },
            "bootstrap_resamples_used": comp["resamples_used"],
            "bootstrap_missing_class_skipped": comp["resamples_missing_class_skipped"],
            "recall_resamples_skipped": ext["paired_bootstrap"]["recall_resamples_missing_class_skipped"],
            "template_free_83": ext["template_subgroup"]["groups"]["template_free_83"],
            "template_17": {k: v for k, v in ext["template_subgroup"]["groups"]["template_17"].items() if k != "classes"},
        }

    for seed in (83, 84):
        summary["lists"][f"seed{seed}"] = json.loads((V5 / f"lists/sampling_summary_seed{seed}.json").read_text())
    summary["error_cases"] = json.loads((V5 / "errors/train_error_summary.json").read_text())
    summary["error_case_review"] = json.loads((V5 / "notes/error_case_review.json").read_text())

    vdir = V5 / "verified_e2_seed83"
    cand_v = json.loads((vdir / "candidate/verification.json").read_text())
    base_v = json.loads((vdir / "baseline/verification.json").read_text())
    comp_v = json.loads((vdir / "compare.json").read_text())
    summary["export_check"] = {
        "candidate": "e2_seed83 (seed-83 highest point estimate)",
        "directory": "runs/obb_v5/verified_e2_seed83",
        "candidate_onnx_bytes": cand_v["onnx_bytes"], "candidate_onnx_sha256": cand_v["onnx_sha256"],
        "candidate_zip_sha256": comp_v["candidate_zip_sha256"],
        "candidate_verification_passed_16_items": "格式检查日志 16 项 PASS；真实图 PyTorch/ONNX 原始输出最大差异 "
                                                   f"box={cand_v['raw_output_parity']['max_abs_box_px']:.6f}px, "
                                                   f"score={cand_v['raw_output_parity']['max_abs_class_score']:.2e}, "
                                                   f"angle={cand_v['raw_output_parity']['max_abs_angle_rad']:.2e}",
        "baseline_onnx_sha256": base_v["onnx_sha256"],
        "baseline_verification_parity": base_v["raw_output_parity"],
        "onnx_validation_map50_95_candidate": cand_v["validation"]["polygon_mAP50_95"],
        "onnx_validation_map50_95_baseline": base_v["validation"]["polygon_mAP50_95"],
        "onnx_compare_delta": comp_v["polygon_mAP50_95_delta"],
        "onnx_compare_ci95": comp_v["paired_image_bootstrap_95pct"],
        "zip_namelist": ["model.onnx"],
    }
    summary["notes"] = {
        "blind_test": "未创建也未执行新图盲测集（无新增真图）；所有结论仅限公开 100 张调参集",
        "a1_attribution": "protocol §2.3 的 2/3 外接凸包/铜线终点统一与无 2/3/4 图查漏标落地清单未在 protocol.md 中出现；E1 缺陷类变化不得单独归因于修标，存在标签口径混杂。",
        "verdict": "增益未验证：seed83 E2 点估计最高 (+0.26pp vs v4，CI 跨 0)，但 seed84 复跑 E2 vs E1 为 -0.58pp 且 E1 在 seed84 点估计更高；五缺陷均值 CI 均跨 0。按协议 §4.2 保留 v4 为提交候选，仅报告实测差值。",
    }
    out = V5 / "deliverables/phase2_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("wrote", out)
    # concise tables for terminal
    for name in ["v4"] + EXPS:
        m = summary["models"][name]
        print(f"{name:12s} mAP50={100*m['polygon_mAP50']:.2f} mAP50-95={100*m['polygon_mAP50_95']:.2f} "
              f"AP75={100*m['polygon_AP75']:.2f} defect5={100*m['five_defect_mean_AP50_95']:.2f} "
              f"cls234={m['classes']['Left_Pad_Stray_Copper']['AP50_95']*100:.2f}/"
              f"{m['classes']['Right_Pad_Stray_Copper']['AP50_95']*100:.2f}/"
              f"{m['classes']['Coil_Stray_Copper']['AP50_95']*100:.2f}")


if __name__ == "__main__":
    main()
