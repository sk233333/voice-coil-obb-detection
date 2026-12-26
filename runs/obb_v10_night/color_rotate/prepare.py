from pathlib import Path
import cv2, numpy as np, yaml, json, random
root=Path(__file__).resolve().parents[3]
source=root/'runs/obb_v10_night/rare_rotate/data'
original=root/'runs/obb_v8_probes/data'
out=Path(__file__).resolve().parent/'data2'
for part in ['images','labels']:
 for split in ['train','val']:(out/part/split).mkdir(parents=True,exist_ok=True)
records={};rng=np.random.default_rng(20261226)
for split in ['train','val']:
    for src in sorted((original/'images'/split).glob('*.bmp')):
        name=src.name
        if split=='train' and '__rep' in name:
            rotated=source/'images/train'/name
            pixels=cv2.imread(str(rotated))
            hsv=cv2.cvtColor(pixels,cv2.COLOR_BGR2HSV).astype(np.float32)
            s_gain=float(rng.uniform(.78,1.22));v_gain=float(rng.uniform(.72,1.28))
            hsv[:,:,1]*=s_gain;hsv[:,:,2]*=v_gain
            pixels=cv2.cvtColor(np.uint8(np.clip(hsv,0,255)),cv2.COLOR_HSV2BGR)
            cv2.imwrite(str(out/'images/train'/name),pixels)
            src_lab=source/'labels/train'/(Path(name).stem+'.txt')
            (out/'labels/train'/(Path(name).stem+'.txt')).symlink_to(src_lab.resolve())
            records[name]={'s':s_gain,'v':v_gain}
        else:
            (out/'images'/split/name).symlink_to(src.resolve())
            lab=original/'labels'/split/(Path(name).stem+'.txt')
            (out/'labels'/split/lab.name).symlink_to(lab.resolve())
cfg=yaml.safe_load((original/'data.yaml').read_text());cfg['path']=str(out);(out/'data.yaml').write_text(yaml.safe_dump(cfg))
(Path(__file__).resolve().parent/'color.json').write_text(json.dumps(records,indent=2))
print('augmented',len(records))
