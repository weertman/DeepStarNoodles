#!/usr/bin/env python3
"""Annotated judge-vs-truth example panels -> examples/<rank>_<uid>.png

Left panel: H9 arms as in the judges' overlay.  Added marks at each tip:
  ring colour = truth at 8 px (green TP, red FP, orange duplicate);
  'x' next to the ring = at least one judge rejected the arm.
  cyan + = truth tip of a GT arm H9 missed at 8 px; magenta o = judge-claimed missed tip (J1 solid, J2 dashed-ish thin).
Bottom table: per arm, truth vs J1 / J2 verdict (confidence).
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE, HEAD = 2, 44
REJ = {"not_an_arm", "duplicate", "wrong_path"}
EX = [("1_success_other_star", "task_2262412_frame_000042"),
      ("2_target_identity_inverted", "task_2262339_frame_000000"),
      ("3_false_reject_edge_on", "task_2262352_frame_000021"),
      ("4_localisation_errors_invisible", "task_2262328_frame_000044"),
      ("5_duplicates_mixed_clear", "task_2262444_frame_000015"),
      ("6_urchin_catch_and_missed_tips", "task_2262330_frame_000048")]
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 17)
FH = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
GT_COL = {"TP": (40, 220, 90), "FP": (255, 60, 60), "duplicate": (255, 160, 0)}

truth = json.load(open(HERE / "truth.json"))["crops"]
J = {1: {}, 2: {}}
for rec in json.load(open(HERE / "judgements.json")):
    for c in rec["result"]["crops"]:
        J[rec["judge"]][c["uid"]] = c
preds = json.load(open(ROOT / "ours_hc" / "readout" / "val_preds_h9.json"))


def pts(s):
    out = []
    for p in (s or "").split(";"):
        v = [float(x) for x in p.replace(",", " ").split()]
        if len(v) >= 2:
            out.append(v[:2])
    return out


(HERE / "examples").mkdir(exist_ok=True)
for tag, uid in EX:
    t = truth[uid]
    im = Image.open(HERE / "overlays" / f"{uid}.png").convert("RGB")
    W, H = im.size
    n = t["n_pred"]
    rows_per_col = (n + 1) // 2
    table_h = 70 + 26 * rows_per_col
    out = Image.new("RGB", (W, H + table_h), (18, 18, 18)); out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    v1 = {a["id"]: a for a in J[1][uid]["arms"]}; v2 = {a["id"]: a for a in J[2][uid]["arms"]}
    raw = [np.asarray(a, np.float32).reshape(-1, 2) for a in preds[uid]]
    for num in range(1, n + 1):
        g = t["tol8"]["arms"][str(num)]["verdict"]
        tip = raw[t["pred_index_by_number"][str(num)]][-1] * SCALE + [0, HEAD]
        x, y = float(tip[0]), float(tip[1])
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=GT_COL[g], width=3)
        if v1[num]["verdict"] in REJ or v2[num]["verdict"] in REJ:
            d.line([x + 10, y - 18, x + 22, y - 6], fill=(255, 255, 255), width=3)
            d.line([x + 10, y - 6, x + 22, y - 18], fill=(255, 255, 255), width=3)
    for m in t["tol8"]["missed"]:
        x, y = m["tip_xy_overlay"]
        d.line([x - 10, y, x + 10, y], fill=(0, 230, 255), width=3); d.line([x, y - 10, x, y + 10], fill=(0, 230, 255), width=3)
    for jn, w in ((1, 3), (2, 1)):
        for x, y in pts(J[jn][uid].get("missed_tip_points_1024px")):
            d.ellipse([x - 12, y - 12, x + 12, y + 12], outline=(255, 0, 255), width=w)
    y0 = H + 8
    d.text((10, y0), f"{uid}  [{t['source_family']}, {t['arm_bin']} arms]   truth: n_gt={t['n_gt']}, H9 missed {t['tol8']['n_missed']} at 8 px   "
                     f"judges' missed count: J1={J[1][uid]['missed_arms']}  J2={J[2][uid]['missed_arms']}", font=FH, fill=(235, 235, 235))
    d.text((10, y0 + 28), "ring = truth (green TP / red FP / orange dup), x = a judge rejected, cyan + = GT tip H9 missed, magenta o = judge-claimed missed tip (thick J1, thin J2)",
           font=F, fill=(170, 170, 170))
    for num in range(1, n + 1):
        col, r = divmod(num - 1, rows_per_col)
        g = t["tol8"]["arms"][str(num)]; gtxt = f"{g['verdict']}({g['chamfer_px']:.0f}px)" if g["chamfer_px"] is not None else g["verdict"]
        a1, a2 = v1[num], v2[num]
        s = f"#{num:<2d} truth {gtxt:<15s} J1 {a1['verdict']:<14s}{a1['confidence']:.2f}  J2 {a2['verdict']:<14s}{a2['confidence']:.2f}"
        rj = (a1["verdict"] in REJ) or (a2["verdict"] in REJ)
        ok = rj == (g["verdict"] != "TP")
        d.text((10 + col * (W // 2), y0 + 62 + 26 * r), s, font=F, fill=(200, 255, 200) if ok else (255, 150, 150))
    out.save(HERE / "examples" / f"{tag}_{uid}.png", optimize=True)
    print(tag, uid)
