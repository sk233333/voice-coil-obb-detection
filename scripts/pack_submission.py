"""生成官方要求的 submission.zip（根目录只能有 model.onnx）。

    .venv/bin/python scripts/pack_submission.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "submission" / "model.onnx"
ZIP = ROOT / "submission" / "submission.zip"


def main():
    if not MODEL.exists():
        raise SystemExit(f"[error] 缺少 {MODEL}，先运行 export_onnx.py")
    if MODEL.stat().st_size > 300 * 1024 * 1024:
        raise SystemExit("[error] model.onnx 超过 300 MB")

    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(MODEL, arcname="model.onnx")

    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
    assert names == ["model.onnx"], names
    print("[done]", ZIP, f"({ZIP.stat().st_size / 1e6:.2f} MB)")
    print("[contents]", names)
    print("[next] 上传到 Codabench 的'模型格式验证'阶段，确认 format_ok = 1.0")


if __name__ == "__main__":
    main()
