"""下载官方公开数据集（两个 split 必须保持独立目录）。

    .venv/bin/python scripts/download_data.py --split val      # 调参集 0.75 GB
    .venv/bin/python scripts/download_data.py --split train   # 训练集 4.61 GB
    .venv/bin/python scripts/download_data.py --split all --dest /mnt/disk/obb_raw

注意：
  - 官方 zip 合计约 5.35 GB，解压后 BMP 图片占用更大，请先确保目标盘有 ~12 GB 可用。
  - 两组存在少量同名但内容不同的图片，严禁合并到同一目录。
  - 脚本只下载与解压，不会生成标签；标签需参赛者自行标注到 data/labels/{train,val}。
"""
import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "train": ("1163930", "obb_train_images_600.zip", "train_images/", "images/train"),
    "val": ("1163928", "obb_tuning_images_100.zip", "tuning_images/", "images/val"),
}
BASE = "https://www.codabench.org/datasets/download/id/{}/"


def free_bytes(path):
    return shutil.disk_usage(path).free


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "all"], default="val")
    p.add_argument("--dest", default=str(ROOT / "data" / "raw"),
                   help="zip 存放目录，可指向外挂盘")
    p.add_argument("--extract", action="store_true", help="下载后解压到 data/images/<split>")
    a = p.parse_args()

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    keys = list(SOURCES) if a.split == "all" else [a.split]

    for key in keys:
        did, zipname, inner, target = SOURCES[key]
        zpath = dest / zipname
        url = BASE.format(did)
        print(f"[{key}] {url} -> {zpath}")
        subprocess.run(["curl", "-fL", "-C", "-", "--retry", "3", "-o", str(zpath), url], check=True)
        print(f"[{key}] 下载完成 {zpath.stat().st_size / 1e9:.2f} GB")
        with zipfile.ZipFile(zpath) as z:
            n = len(z.namelist())
        print(f"[{key}] zip 内 {n} 个条目，内部目录 {inner}")

        if a.extract:
            out = ROOT / "data" / target
            need = zpath.stat().st_size * 3
            if free_bytes(ROOT) < need:
                print(f"[skip] 空间不足（解压预估需 {need / 1e9:.1f} GB），请清理空间或换盘")
                continue
            with zipfile.ZipFile(zpath) as z:
                for member in z.infolist():
                    if member.is_dir() or not member.filename.startswith(inner):
                        continue
                    rel = member.filename[len(inner):]
                    if not rel or rel.endswith("/"):
                        continue
                    dst = out / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(dst, "wb") as f:
                        shutil.copyfileobj(src, f)
            print(f"[{key}] 已解压到 {out}（与其它 split 保持独立）")

    print("[done] 下一步：自行标注，标签写入 data/labels/train 与 data/labels/val")


if __name__ == "__main__":
    main()
