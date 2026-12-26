import json
from pathlib import Path

import yaml

work = Path(__file__).resolve().parent
root = work.parents[1]
source = root / "data_clean_v2"
baseline_yaml = root / "data_clean_v2_no_dark.yaml"
config = yaml.safe_load(baseline_yaml.read_text())
images = [Path(line) for line in Path(config["train"]).read_text().splitlines()]
crops = [path for path in images if path.name.startswith("x4_")]
originals_and_repeats = [path for path in images if not path.name.startswith("x4_")]
assert len(images) == len(set(images)) == 747 and len(crops) == 38
assert all(path.is_file() for path in images)
assert not any(path.name.startswith("dk_") for path in images)

records = json.loads((source / "stats.json").read_text())["zoom_records"]
covered = {(record["src"], int(record["out"].rsplit("_", 2)[1])) for record in records}
targets = []
for image in sorted((root / "data/images/train").glob("*.bmp")):
    label = root / "data/labels_v2/train" / f"{image.stem}.txt"
    num_targets = sum(row.split()[0] == "4" for row in label.read_text().splitlines() if row.strip())
    targets.extend((image.name, index) for index in range(1, num_targets + 1))

# Allocate at least one replacement per original image. Favor missed targets
# when choosing which originals receive a second slot.
missed = [name for name, index in targets if (name, index) not in covered]
unique_images = sorted({name for name, _ in targets})
priority = list(dict.fromkeys([*missed, *unique_images]))
replacements = unique_images + priority[:len(crops) - len(unique_images)]
assert len(replacements) == len(crops)
assert set(missed).issubset(replacements)
assert all(replacements.count(name) >= 2 for name in missed)

image_dir = work / "images/train"
label_dir = work / "labels/train"
image_dir.mkdir(parents=True, exist_ok=True)
label_dir.mkdir(parents=True, exist_ok=True)
aliases = []
for index, name in enumerate(replacements, 1):
    image = root / "data/images/train" / name
    label = root / "data/labels_v2/train" / f"{image.stem}.txt"
    alias_stem = f"full_{index:02d}_{image.stem}"
    alias = image_dir / f"{alias_stem}{image.suffix}"
    alias.symlink_to(image)
    (label_dir / f"{alias_stem}.txt").write_bytes(label.read_bytes())
    aliases.append(alias)

manifest = work / "train_full.txt"
manifest.write_text("".join(f"{path}\n" for path in [*originals_and_repeats, *aliases]))
config["train"] = str(manifest)
(work / "data_full.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
print(json.dumps({
    "ab_train_images_each": len(images),
    "common_images": len(originals_and_repeats),
    "replaced_crops": len(crops),
    "full_image_sources": len(unique_images),
    "priority_sources": sorted(set(missed)),
}, indent=2))
