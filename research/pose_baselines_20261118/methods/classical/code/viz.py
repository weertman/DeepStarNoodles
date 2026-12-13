"""Visual check: image | prob maps | prediction (yellow) over GT (green). python viz.py probs.npz out.jpg idx,idx,... [cfg json]"""
import sys, json, numpy as np, cv2
from decompose import decompose as _skel
from track import track as _track
def decompose(pt, pd, method='skel', **cfg):
    if method == 'unionclf':
        from trace_clf import union_clf
        return union_clf(pt, pd, **cfg)
    if method == 'trackclf':
        from trace_clf import track_clf
        return track_clf(pt, pd, **cfg)
    return (_track if method == 'track' else _skel)(pt, pd, **cfg)
z = np.load(sys.argv[1]); idx = [int(i) for i in sys.argv[3].split(",")]
cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
D = "$CAMPAIGN/data/"
rows = {json.loads(l)["uid"]: json.loads(l) for l in open(D + "val.jsonl")}
tiles = []
for i in idx:
    u = z["uids"][i]; im = cv2.imread(D + rows[u]["image"])
    pt = z["tube"][i].astype(np.float32); pd = z["disc"][i].astype(np.float32)
    pm = np.dstack([pd * 255, pt * 255, np.zeros_like(pt)]).astype(np.uint8)
    ov = im.copy()
    for g in rows[u]["arms_gt"]:
        cv2.polylines(ov, [np.round(np.array(g)).astype(np.int32)], False, (0, 200, 0), 5)
    for p in decompose(pt, pd, **cfg):
        p = np.round(p).astype(np.int32); cv2.polylines(ov, [p], False, (255, 0, 255), 2); cv2.circle(ov, tuple(p[0]), 4, (0, 0, 255), -1); cv2.circle(ov, tuple(p[-1]), 4, (255, 255, 0), -1)
    tiles.append(np.hstack([cv2.resize(im, (320, 320)), cv2.resize(pm, (320, 320)), cv2.resize(ov, (320, 320))]))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[k * 2:k * 2 + 2]) for k in range(len(tiles) // 2)]))
