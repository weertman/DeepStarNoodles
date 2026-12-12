"""Light internals for YOLO26s-pose (base config, methods/yolo_pose/final/config_base.json, single view): rerun the frozen
predictor with the raw confidence floor lowered to 0.05, keep every raw detection's score + keypoints, and re-apply the
frozen post-processing (conf 0.4, Chamfer de-dup 7 px) offline. Lowering the raw floor cannot change the >= 0.4
survivors of score-ordered NMS; checked against preds_base/yolo_pose.json.
-> cache/yolo_<clip>.npz (object arrays), results/check_yolo.json, then score-crossing stats -> results/extra_yolo.json
"""
import importlib.util, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc/temporal/diagnose'
YD = ROOT / 'methods/yolo_pose/final'


def run():
    spec = importlib.util.spec_from_file_location('yolo_pred', YD / 'predictor.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cfg = json.loads((YD / 'config_base.json').read_text())
    cfg['weights'] = str(YD / cfg['weights']); conf0 = cfg['conf']; cfg['conf'] = 0.05
    P = mod.Predictor('cuda', **cfg)
    post = dict(P.post); post['conf'] = conf0
    check = {}
    for clip in ['flip_i2', 'sleepy_t04A']:
        base = ROOT / 'viz/clips' / clip
        fr = [f for f in (json.loads(l) for l in open(base / 'frames.jsonl')) if f['detected']]
        ref = json.load(open(base / 'preds_base' / 'yolo_pose.json'))
        S, Kp, polys = [], [], {}
        for i in range(0, len(fr), 16):
            ims = [np.asarray(Image.open(base / f['image']).convert('RGB')) for f in fr[i:i + 16]]
            canv = [np.pad(im, ((P.pad, P.pad), (P.pad, P.pad), (0, 0)), constant_values=114) for im in ims]
            raw = P._net(canv)
            for f, im, (sc, xy) in zip(fr[i:i + 16], ims, raw):
                kp = mod.unview_points(xy - P.pad, (0, 0, 0), im.shape[0]) if len(sc) else xy
                S.append(sc); Kp.append(kp)
                polys[f['uid']] = mod.postprocess(sc, kp, **post)
        nm, mx = 0, 0.0
        for f in fr:
            a, b = polys[f['uid']], ref[f['uid']]
            if len(a) != len(b):
                nm += 1; continue
            for p, q in zip(a, b):
                mx = max(mx, float(np.abs(np.asarray(p) - np.asarray(q)).max()))
        check[clip] = {'frames': len(fr), 'count_mismatch_frames': nm, 'max_abs_px': round(mx, 4)}
        print(clip, check[clip], flush=True)
        np.savez_compressed(OUT / 'cache' / f'yolo_{clip}.npz', uids=np.array([f['uid'] for f in fr]),
                            scores=np.array(S, dtype=object), kpts=np.array(Kp, dtype=object), conf=conf0, dedup_px=post['dedup_px'])
    json.dump(check, open(OUT / 'results' / 'check_yolo.json', 'w'), indent=1)


if __name__ == '__main__':
    run()
