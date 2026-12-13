"""Like viz.py but for named val uids, tiled into one image.  python viz_uids.py preds.json out.jpg uid1 uid2 ..."""
import json, sys
from pathlib import Path
import cv2, numpy as np
PB = Path("/workspace/pb")
preds = json.load(open(sys.argv[1])); rows = {json.loads(l)["uid"]: json.loads(l) for l in open(PB / "data/val.jsonl")}
tiles = []
for u in sys.argv[3:]:
    r = rows[u]; im = cv2.imread(str(PB / "data" / r["image"])); g = im.copy()
    for a in r["arms_gt"]:
        a = np.asarray(a).astype(np.int32); cv2.polylines(g, [a], False, (0, 255, 0), 1); cv2.circle(g, tuple(a[0]), 3, (0, 255, 0), -1)
    for a in preds[u]:
        a = np.asarray(a).astype(np.int32); cv2.polylines(g, [a], False, (0, 0, 255), 1); cv2.circle(g, tuple(a[0]), 3, (0, 0, 255), -1)
    cv2.putText(g, f"{u[-22:]} gt {len(r['arms_gt'])} pred {len(preds[u])}", (5, 20), 0, 0.5, (255, 255, 255), 1)
    tiles.append(np.concatenate([im, g], 1))
cv2.imwrite(sys.argv[2], np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
