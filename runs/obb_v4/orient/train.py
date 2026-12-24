"""Fixed train-only class/long-axis repeat sampling and standard YOLO11n-OBB tuning."""
import csv
import hashlib
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
START = ROOT / "runs/obb_v2_no_dark/weights/best.pt"
SEED = 83
CORES = sorted(set(range(8, 12)).intersection(os.sched_getaffinity(0))) or sorted(os.sched_getaffinity(0))[:4]
os.sched_setaffinity(0, CORES)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(len(CORES))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config/yolo")
os.environ["MPLCONFIGDIR"] = str(WORK / "config/mpl")
for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils import torch_utils

torch_utils.NUM_THREADS = len(CORES)
torch.set_num_threads(len(CORES))
cv2.setNumThreads(0)


def scan():
    groups, frequencies = [], Counter()
    for image in sorted((ROOT / "data/images/train").glob("*.bmp")):
        with image.open("rb") as stream:
            stream.seek(18)
            w, h = struct.unpack("<ii", stream.read(8))
        labels = ROOT / "data/labels_v2/train" / f"{image.stem}.txt"
        bins, geometries, classes = set(), set(), set()
        for line in labels.read_text().splitlines():
            cls, *coords = line.split()
            cls = int(cls)
            classes.add(cls)
            if cls not in (2,3):
                continue
            points = np.asarray(coords, np.float32).reshape(4, 2) * np.array([w, abs(h)], np.float32)
            (x,y), (a,b), angle = cv2.minAreaRect(points)
            angle = (angle + 90 * (b > a)) % 180
            acute = min(angle, 180-angle)
            bucket = min(2, int(acute // 30))
            bins.add((cls, bucket))
            # Neighbourhood of nearly identical ORIGINAL box geometries. Cardinality is
            # counted per image so two co-occurring boxes do not add extra weight.
            geometries.add((cls, round(x/w/.05), round(y/abs(h)/.05),
                            round(max(a,b)/w/.05), round(min(a,b)/w/.05), round(angle/10)))
        frequencies.update(bins)
        groups.append(dict(image=image, label=labels, bins=bins, shapes=geometries, classes=classes))
    assert len(groups)==600 and len(frequencies)==6
    return groups, frequencies


def sample(rows, counts):
    rng = np.random.default_rng(SEED)
    oriented = [i for i,r in enumerate(rows) if r["bins"]]
    others = [i for i,r in enumerate(rows) if not r["bins"]]
    labels_by_shape = Counter(s for i in oriented for s in rows[i]["shapes"])
    weights = {i: max(min(2.5, math.sqrt((1-.99**max(counts.values()))/(1-.99**counts[key])))
                      for key in rows[i]["bins"]) for i in oriented}
    total = Counter()
    chosen, chosen_set = [], set()
    def add(i):
        # Only geometries seen in at least 40 distinct source images get a
        # group-level cap, 42 slots of 240. All other real directions stay eligible.
        if any(labels_by_shape[s]>=40 and total[s]>=42 for s in rows[i]["shapes"]):
            return False
        chosen.append(i)
        chosen_set.add(i)
        total.update(rows[i]["shapes"])
        return True

    # Include actual images from each observed class-angle bin.
    for key in sorted(counts, key=lambda x:(counts[x],x)):
        if any(key in rows[i]["bins"] for i in chosen):
            continue
        candidates = [i for i in oriented if key in rows[i]["bins"] and i not in chosen_set]
        add(int(rng.choice(candidates)))
    races = [(rng.exponential(1/weights[i]), i) for i in oriented if i not in chosen_set]
    for _,i in sorted(races):
        if len(chosen)>=140:
            break
        add(i)
    assert len(chosen)==140
    # Sixteen additional slots favour training images with a rarer angle.
    # Each original is repeated at most once.
    extras = [i for i in chosen if any(counts[k]<=20 for k in rows[i]["bins"])]
    for _,i in sorted((rng.exponential(1/weights[i]), i) for i in extras):
        if len(chosen)==156:
            break
        add(i)
    assert len(chosen)==156
    rare_context = [i for i in others if rows[i]["classes"] != {0}]
    normals = [i for i in others if rows[i]["classes"] == {0}]
    chosen.extend(rare_context)
    chosen.extend(rng.choice(normals, 240-len(chosen), replace=False).tolist())
    assert len(chosen)==240 and max(Counter(chosen).values())<=2
    retained = Counter(k for i in chosen for k in rows[i]["bins"])
    return chosen, retained


def run():
    if (WORK/"train").exists():
        raise FileExistsError("Training directory already exists")
    rows, counts = scan()
    schedule, sampled = sample(rows, counts)
    params = dict(epochs=6,batch=8,imgsz=640,workers=0,device="cpu",deterministic=True,
                  seed=SEED,optimizer="AdamW",lr0=.00025,lrf=.1,cos_lr=True,
                  warmup_epochs=0.,warmup_bias_lr=.00025,momentum=.937,weight_decay=.0005,nbs=32,
                  freeze=10,mosaic=0.,close_mosaic=0,fliplr=0.,flipud=0.,degrees=0.,
                  translate=0.,scale=0.,shear=0.,perspective=0.,mixup=0.,cutmix=0.,
                  copy_paste=0.,hsv_h=0.,hsv_s=0.,hsv_v=.12,val=False,amp=False,
                  save=True,plots=False)
    def labels(counter):
        return {f"class{c}_bin{b}":n for (c,b),n in sorted(counter.items())}
    protocol = {"initial_weight":str(START),"weight_sha256":hashlib.sha256(START.read_bytes()).hexdigest(),
                "seed":SEED, "cores":CORES, "class_angle_source_images":labels(counts),
                "class_angle_sampled_slots":labels(sampled),
                "slots":len(schedule), "distinct_sources":len(set(schedule)),
                "orientation_bins_degrees":"[0,30), [30,60), [60,90]",
                "weight":"max over same-image bins of min(2.5,sqrt((1-beta^nmax)/(1-beta^n))), beta=.99",
                "shape_cap":"42 of 240 slots for each quantized geometry originally seen on at least 40 images",
                "checkpoint":"fixed final epoch, regardless of validation results",
                "training_args":params,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "papers":["https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html",
                          "https://openaccess.thecvf.com/content_CVPR_2019/html/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.html"]}
    root = WORK/"dataset"
    for kind in ("images","labels"):
        for split in ("train","val"):
            (root/kind/split).mkdir(parents=True,exist_ok=True)
    with (WORK/"samples.csv").open("x",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["slot","source","class_angle_bins","source_label_sha256"])
        for n,i in enumerate(schedule):
            r=rows[i]
            key=f"{n:03}_{r['image'].stem}"
            (root/"images/train"/(key+".bmp")).symlink_to(r["image"])
            (root/"labels/train"/(key+".txt")).symlink_to(r["label"])
            writer.writerow([n,r["image"].name,str(sorted(r["bins"])),hashlib.sha256(r["label"].read_bytes()).hexdigest()])
    for image in sorted((ROOT/"data/images/val").glob("*.bmp")):
        (root/"images/val"/image.name).symlink_to(image)
        label = ROOT/"data/labels_v2/val"/(image.stem+".txt")
        (root/"labels/val"/label.name).symlink_to(label)
    cfg = yaml.safe_load((ROOT/"data_clean_v2.yaml").read_text())
    cfg.update(path=str(root),train="images/train",val="images/val")
    (WORK/"dataset.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    protocol["sample_manifest_sha256"]=hashlib.sha256((WORK/"samples.csv").read_bytes()).hexdigest()
    (WORK/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print(json.dumps(protocol,ensure_ascii=False),flush=True)
    YOLO(str(START),task="obb").train(data=str(WORK/"dataset.yaml"),project=str(WORK),
                                     name="train",exist_ok=False,**params)
    assert (WORK/"train/weights/last.pt").is_file()


if __name__=="__main__":
    run()
