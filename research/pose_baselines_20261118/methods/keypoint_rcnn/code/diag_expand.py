"""Round 5 diag: why do e06's dump_cands keypoints differ from its in-training eval?  CPU, 2 val crops."""
import sys, cv2, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(2)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rows = C.load_rows("/workspace/pb/data", "val")[:2]
ims = [cv2.cvtColor(cv2.imread("/workspace/pb/data/" + r["image"]), cv2.COLOR_BGR2RGB) for r in rows]
C.install_kp_decoder(M=6, beta=0.0)
for train_flag in (False, True):
    m = C.build_model(**dict(ck["cfg"], pretrained=False)); m.load_state_dict(ck["model"]); m.eval()
    m.roi_heads.score_thresh = 0.3
    C.set_kp_box_expand(m, 0, 0.1, train=train_flag)
    d = C.raw_detections(m, ims, "cpu", amp=False)
    print(train_flag, C.KP_DECODE["expand"], C.KP_DECODE.get("expand_train"), np.round(d[0]["keypoints"][0, :3, :2], 1))
