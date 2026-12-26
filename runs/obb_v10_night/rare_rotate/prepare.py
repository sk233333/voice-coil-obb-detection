from pathlib import Path
import json
import cv2
import numpy as np
import yaml

out = Path(__file__).resolve().parent
base = out.parents[2] / 'runs/obb_v8_probes/data'
images = out/'data/images/train'
labels = out/'data/labels/train'
images.mkdir(parents=True, exist_ok=True)
labels.mkdir(parents=True, exist_ok=True)
records = {}
cv2.setNumThreads(0)
for image in sorted((base/'images/train').glob('*.bmp')):
    label = base/'labels/train'/(image.stem+'.txt')
    rows = np.loadtxt(label,ndmin=2)
    if '__rep' not in image.stem or not np.any(rows[:,0] == 4):
        (images/image.name).symlink_to(image)
        (labels/label.name).symlink_to(label)
        continue
    pixels = cv2.imread(str(image))
    h,w = pixels.shape[:2]
    size = np.array([w,h])
    corners = rows[:,1:].reshape(-1,4,2)*size
    sign = (-1)**len(records)
    for magnitude in (8, 4, 2, 1, 0):
        angle = sign*magnitude
        mat = cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
        updated = cv2.transform(corners,mat)/size
        if np.all((updated >= 0) & (updated <= 1)):
            break
    assert np.all((updated >= 0) & (updated <= 1))
    rotated = cv2.warpAffine(pixels,mat,(w,h),borderMode=cv2.BORDER_REPLICATE)
    assert cv2.imwrite(str(images/image.name),rotated)
    np.savetxt(labels/label.name,np.column_stack((rows[:,0],updated.reshape(-1,8))),fmt=['%d']+['%.9f']*8)
    records[image.name]=angle
for kind in ('images','labels'):
    (out/'data'/kind/'val').symlink_to(base/kind/'val',target_is_directory=True)
assert len(list(images.iterdir()))==len(list(labels.iterdir()))==646
cfg=yaml.safe_load((base/'data.yaml').read_text())
cfg['path']=str(out/'data')
(out/'data.yaml').write_text(yaml.safe_dump(cfg))
(out/'angles.json').write_text(json.dumps(records,indent=2))
print(len(records),'variants',flush=True)
