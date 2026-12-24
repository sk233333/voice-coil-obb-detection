"""本地复刻"模型格式验证"阶段的自检项。

    .venv/bin/python scripts/verify_onnx.py
    .venv/bin/python scripts/verify_onnx.py --model submission/model.onnx

检查：文件大小 / ONNX 合法性 / opset / 输入 / 输出 / 六类别 metadata /
      外部权重 / 自定义算子 / ONNX Runtime 加载与一次样例推理。
"""
import argparse
import ast
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NAMES = {
    0: "Normal_Coil",
    1: "Coil_displacement",
    2: "Left_Pad_Stray_Copper",
    3: "Right_Pad_Stray_Copper",
    4: "Coil_Stray_Copper",
    5: "Coil_missing",
}
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="submission/model.onnx")
    a = p.parse_args()
    path = Path(a.model)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"[error] 找不到 {path}")

    size_mb = path.stat().st_size / 1024 / 1024
    check("文件大小 <= 300 MB", size_mb <= 300, f"{size_mb:.2f} MB")

    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    check("onnx.checker 合法性", True)

    opsets = {(o.domain or ""): o.version for o in model.opset_import}
    check("opset == 17", opsets.get("", opsets.get("ai.onnx")) == 17, str(opsets))

    inputs = list(model.graph.input)
    init_names = {i.name for i in model.graph.initializer}
    real_inputs = [i for i in inputs if i.name not in init_names]
    check("单一输入", len(real_inputs) == 1, f"{len(real_inputs)} 个")
    if real_inputs:
        i = real_inputs[0]
        dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
        elem = i.type.tensor_type.elem_type
        check("输入名 images", i.name == "images", i.name)
        check("输入 float32", elem == onnx.TensorProto.FLOAT, f"elem_type={elem}")
        check("输入形状 [1,3,640,640]", dims == [1, 3, 640, 640], str(dims))

    outputs = list(model.graph.output)
    out_shapes = []
    for o in outputs:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        out_shapes.append((o.name, dims, o.type.tensor_type.elem_type))
    check("输出为 float32", all(x[2] == onnx.TensorProto.FLOAT for x in out_shapes), str(out_shapes))
    # 六类 OBB 原始 head 输出: 4(box) + 6(cls) + 1(angle) = 11, 640 输入下 8400 anchors
    ok_shape = any(d == [1, 11, 8400] for _, d, _ in out_shapes)
    check("输出形状 (1,11,8400)", ok_shape, str(out_shapes))

    external = [i.name for i in model.graph.initializer
                if i.data_location == onnx.TensorProto.EXTERNAL]
    check("无外部权重", not external, str(external[:5]))

    standard = {s.name for s in onnx.defs.get_all_schemas_with_history()}
    bad_ops = sorted({n.op_type for n in model.graph.node
                      if (n.domain or "") not in ("", "ai.onnx") or n.op_type not in standard})
    check("无自定义算子", not bad_ops, str(bad_ops[:10]))

    meta = {}
    for kv in model.metadata_props:
        meta[kv.key] = kv.value
    try:
        names = ast.literal_eval(meta.get("names", "{}"))
        names = {int(k): v for k, v in names.items()}
    except Exception as e:
        names = {}
        print("[warn] names 解析失败:", e)
    check("六类别信息与顺序", names == EXPECTED_NAMES, str(names))
    check("task == obb", meta.get("task") == "obb", meta.get("task", "<缺失>"))
    check("metadata imgsz == [640,640]",
          str(ast.literal_eval(meta.get("imgsz", "[]"))) == "[640, 640]", meta.get("imgsz", "<缺失>"))

    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feed = {sess.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)}
        _ = sess.run(None, feed)
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        dt = (time.perf_counter() - t0) * 1000
        finite = all(np.isfinite(o).all() for o in outs)
        check("ONNX Runtime 样例推理", True, f"CPU {dt:.1f} ms/图")
        check("输出无 NaN/Inf", finite, str([o.shape for o in outs]))
    except Exception as e:
        check("ONNX Runtime 样例推理", False, repr(e))

    failed = [n for n, ok, _ in RESULTS if not ok]
    print("\n" + "=" * 58)
    if failed:
        print(f"[结论] {len(failed)} 项未通过: {failed}")
        raise SystemExit(1)
    print(f"[结论] 全部 {len(RESULTS)} 项通过，可打包提交")


if __name__ == "__main__":
    main()
