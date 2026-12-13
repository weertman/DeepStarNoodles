#!/usr/bin/env python3
"""Build the AI-judge experiment on val crops (H9 predictions).

    python build.py            # sample, render overlays, write truth + batches

Outputs (all in this folder):
  sample.json             120 val uids, stratified by source_family x arm-count bin, seed 20261126
  overlays/<uid>.png      left: crop x2 with numbered H9 arms; right: clean crop x2.  No ground truth.
  truth.json              GT verdicts per predicted arm (8 px and 4 px) and missed GT arms.  Judges must not see it.
  batches/batch_XX.json   12 x 10 uids + overlay paths
"""
import json, math, sys, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # RUNS/pose_baselines_20261118
for core in (Path("$DSN_REPO/CORE"), ROOT / "core_snapshot"):
    if core.exists():
        sys.path.insert(0, str(core))
from deepstarnoodles.evaluate_decode import match_arms, chamfer, _resample_polyline  # noqa: E402

SEED = 20261126
N_SAMPLE = 120
BATCH = 10
SCALE = 2                                   # 512 -> 1024
GAP = 16
HEAD = 44
PRED = ROOT / "ours_hc" / "readout" / "val_preds_h9.json"
VAL = ROOT / "data" / "val.jsonl"

# Kelly-style distinct colours, bright enough to read on dark and light water.
# Distinct colours, ordered so consecutive (neighbouring) arms differ strongly; no repeats up to 22 arms.
PALETTE = ["#FF3B30", "#FFD60A", "#0A84FF", "#34C759", "#FF2DAF", "#00E5FF", "#FF9500", "#FFFFFF",
           "#BF5AF2", "#B4FF00", "#FF6F91", "#00C7A0", "#7D7AFF", "#E0C080", "#5AC8FA", "#D0FF60",
           "#FFB0E0", "#40FF90", "#A0A0FF", "#FF7A00", "#80FFEE", "#FF5E5E"]
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
FONT_HEAD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)


def stratum(n):
    return "3-7" if n <= 7 else "8-12" if n <= 12 else "13+"


def sample(rows):
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["source_family"], stratum(len(r["arms_gt"])))].append(r)
    keys = sorted(strata)
    # proportional allocation, at least 1 per non-empty stratum, largest remainder
    exact = {k: N_SAMPLE * len(strata[k]) / len(rows) for k in keys}
    alloc = {k: max(1, int(exact[k])) for k in keys}
    rest = N_SAMPLE - sum(alloc.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - int(exact[k])), k)):
        if rest <= 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1; rest -= 1
    while rest < 0:                       # only if min-1 overshot
        k = max(keys, key=lambda k: alloc[k] - exact[k]); alloc[k] -= 1; rest += 1
    used_groups, chosen = set(), []
    # strata with fewest distinct groups first so they get their groups
    order = sorted(keys, key=lambda k: (len({r["split_group_id"] for r in strata[k]}), k))
    for k in order:
        pool = strata[k][:]
        rng.shuffle(pool)
        pick = []
        for r in pool:                    # pass 1: unused groups, one per group
            if len(pick) == alloc[k]:
                break
            if r["split_group_id"] not in used_groups:
                pick.append(r); used_groups.add(r["split_group_id"])
        if len(pick) < alloc[k]:          # pass 2: groups repeat; spread over groups
            seen = defaultdict(int)
            for r in pick:
                seen[r["split_group_id"]] += 1
            left = [r for r in pool if r not in pick]
            while len(pick) < alloc[k] and left:
                left.sort(key=lambda r: seen[r["split_group_id"]])
                r = left.pop(0); pick.append(r); seen[r["split_group_id"]] += 1
                used_groups.add(r["split_group_id"])
        chosen += [(k, r) for r in pick]
    rng.shuffle(chosen)
    return chosen, alloc


def number_arms(arms):
    """Order arms clockwise by tip angle around the mean base, so neighbours get consecutive numbers."""
    if not arms:
        return []
    c = np.mean([a[0] for a in arms], 0)
    ang = [math.atan2(a[-1][1] - c[1], a[-1][0] - c[0]) for a in arms]
    return sorted(range(len(arms)), key=lambda i: ang[i])


def colour_order(n):
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


def boxes_overlap(a, b, pad=2):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def render(row, arms, order, out):
    img = Image.open(ROOT / "data" / row["image"]).convert("RGB")
    W = img.width * SCALE
    big = img.resize((W, W), Image.LANCZOS)
    canvas = Image.new("RGB", (2 * W + GAP, W + HEAD), (24, 24, 24))
    canvas.paste(big, (0, HEAD)); canvas.paste(big, (W + GAP, HEAD))
    d = ImageDraw.Draw(canvas)
    d.text((10, 9), f"predicted arms: {len(arms)}   (o = base, number at tip)", font=FONT_HEAD, fill=(240, 240, 240))
    d.text((W + GAP + 10, 9), "same crop, no overlay", font=FONT_HEAD, fill=(240, 240, 240))
    cols = colour_order(len(order))
    pts = {i: np.asarray(arms[i], float) * SCALE + [0, HEAD] for i in order}
    # lines: 1 px dark halo under 2 px colour keeps them visible but thin
    for num, i in enumerate(order):
        p = [tuple(x) for x in pts[i]]
        d.line(p, fill=(0, 0, 0), width=4, joint="curve")
    for num, i in enumerate(order):
        p = [tuple(x) for x in pts[i]]
        d.line(p, fill=cols[num], width=2, joint="curve")
        bx, by = p[0]
        d.ellipse([bx - 5, by - 5, bx + 5, by + 5], outline=(0, 0, 0), width=3)
        d.ellipse([bx - 5, by - 5, bx + 5, by + 5], outline=cols[num], width=2)
    # labels: try positions around the tip, outward first, avoiding other labels and canvas edge
    placed = []
    lines_pts = np.concatenate([pts[i] for i in order]) if order else np.zeros((0, 2))
    for num, i in enumerate(order):
        a = pts[i]
        tip = a[-1]
        back = a[max(0, len(a) - 6)]
        v = tip - back
        base_ang = math.atan2(v[1], v[0]) if np.linalg.norm(v) > 1e-6 else 0.0
        txt = str(num + 1)
        tb = d.textbbox((0, 0), txt, font=FONT)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 6
        best = None
        for rad in (16, 24, 34, 46, 60, 76, 95):
            for k in range(16):
                ang = base_ang + (k // 2 + 1) * (math.pi / 8) * (1 if k % 2 else -1) if k else base_ang
                cx, cy = tip[0] + rad * math.cos(ang), tip[1] + rad * math.sin(ang)
                box = (cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2)
                if box[0] < 2 or box[2] > W - 2 or box[1] < HEAD + 2 or box[3] > W + HEAD - 2:
                    continue
                if any(boxes_overlap(box, b) for b in placed):
                    continue
                # penalise covering any arm line
                inside = ((lines_pts[:, 0] > box[0] - 2) & (lines_pts[:, 0] < box[2] + 2) &
                          (lines_pts[:, 1] > box[1] - 2) & (lines_pts[:, 1] < box[3] + 2)).sum()
                score = inside * 10 + rad + k
                if best is None or score < best[0]:
                    best = (score, box, (cx, cy))
            if best is not None and best[0] < 60:
                break
        if best is None:  # fallback: clamp at the tip
            cx = min(max(tip[0], tw / 2 + 2), W - tw / 2 - 2); cy = min(max(tip[1], HEAD + th / 2 + 2), W + HEAD - th / 2 - 2)
            best = (0, (cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2), (cx, cy))
        _, box, (cx, cy) = best
        if math.hypot(cx - tip[0], cy - tip[1]) > 20:
            d.line([tuple(tip), (cx, cy)], fill=cols[num], width=1)
        d.rounded_rectangle(box, radius=4, fill=(10, 10, 10), outline=cols[num], width=2)
        d.text((cx, cy), txt, font=FONT, fill=cols[num], anchor="mm")
        placed.append(box)
    canvas.save(out, optimize=True)


def verdicts(dec, gt, tol):
    m = match_arms(dec, gt, tol)
    matched_d = {i: (j, c) for i, j, c in m["matches"]}
    matched_g = {j for _, j, _ in m["matches"]}
    res = {}
    for i, a in enumerate(dec):
        dd = _resample_polyline(a, spacing=2.0)
        ch = [chamfer(dd, g) for g in gt]
        jn = int(np.argmin(ch)) if ch else None
        cn = float(ch[jn]) if ch else None
        if i in matched_d:
            j, c = matched_d[i]
            res[i] = {"verdict": "TP", "gt_arm": int(j), "chamfer_px": round(float(c), 3)}
        elif ch and any(c <= tol and j in matched_g for j, c in enumerate(ch)):
            j = min((j for j, c in enumerate(ch) if c <= tol and j in matched_g), key=lambda j: ch[j])
            res[i] = {"verdict": "duplicate", "gt_arm": int(j), "chamfer_px": round(float(ch[j]), 3),
                      "duplicate_of_pred_index": int(next(ii for ii, (jj, _) in matched_d.items() if jj == j))}
        else:
            res[i] = {"verdict": "FP", "nearest_gt_arm": jn, "chamfer_px": None if cn is None else round(cn, 3)}
    missed = []
    for j, g in enumerate(gt):
        if j in matched_g:
            continue
        ch = [chamfer(_resample_polyline(a, spacing=2.0), g) for a in dec]
        missed.append({"gt_arm": j, "tip_xy_crop": [round(float(x), 1) for x in g[-1]],
                       "base_xy_crop": [round(float(x), 1) for x in g[0]],
                       "tip_xy_overlay": [round(float(g[-1][0]) * SCALE, 1), round(float(g[-1][1]) * SCALE + HEAD, 1)],
                       "nearest_pred_chamfer_px": round(float(min(ch)), 3) if ch else None})
    return m, res, missed


def main():
    rows = [json.loads(l) for l in open(VAL)]
    byuid = {r["uid"]: r for r in rows}
    preds = json.load(open(PRED))
    chosen, alloc = sample(rows)
    (HERE / "overlays").mkdir(exist_ok=True); (HERE / "batches").mkdir(exist_ok=True)
    samp, truth = [], {}
    tot = defaultdict(int)
    for k, r in chosen:
        uid = r["uid"]
        raw = [np.asarray(a, np.float32).reshape(-1, 2) for a in preds[uid]]
        keep = [i for i, a in enumerate(raw) if len(a) >= 2]          # scorer drops <2-point arms
        dec = [raw[i] for i in keep]
        order = number_arms([a.tolist() for a in dec])
        render(r, [a.tolist() for a in dec], order, HERE / "overlays" / f"{uid}.png")
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        arm_num = {i: n + 1 for n, i in enumerate(order)}            # dec index -> shown number
        entry = {"source_family": r["source_family"], "arm_bin": k[1], "n_gt": len(gt), "n_pred": len(dec),
                 "pred_index_by_number": {str(n + 1): keep[i] for n, i in enumerate(order)}}
        for tol, tag in ((8.0, "tol8"), (4.0, "tol4")):
            m, res, missed = verdicts(dec, gt, tol)
            arms = {}
            for i, v in res.items():
                v = dict(v)
                if "duplicate_of_pred_index" in v:
                    v["duplicate_of_number"] = arm_num[v.pop("duplicate_of_pred_index")]
                arms[str(arm_num[i])] = v
                tot[f"{tag}_{v['verdict']}"] += 1
            entry[tag] = {"arms": dict(sorted(arms.items(), key=lambda kv: int(kv[0]))), "missed": missed,
                          "n_missed": len(missed), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
            tot[f"{tag}_missed"] += len(missed)
        truth[uid] = entry
        samp.append({"uid": uid, "image": r["image"], "source_family": r["source_family"], "arm_bin": k[1],
                     "split_group_id": r["split_group_id"], "n_pred": len(dec)})
    (HERE / "sample.json").write_text(json.dumps({"seed": SEED, "split": "val", "n": len(samp),
        "allocation": {f"{a}|{b}": v for (a, b), v in sorted(alloc.items())},
        "distinct_groups": len({s["split_group_id"] for s in samp}), "crops": samp}, indent=1))
    (HERE / "truth.json").write_text(json.dumps({"tolerances_px": [8, 4], "matcher": "deepstarnoodles.evaluate_decode.match_arms",
        "arm_numbers": "as drawn on overlays (clockwise by tip angle around mean base)",
        "coords": "tip/base *_crop in 512-px crop pixels; tip_xy_overlay in left-panel overlay pixels (x2, +44 px header)",
        "totals": dict(tot), "crops": truth}, indent=1))
    for b in range(0, len(samp), BATCH):
        part = samp[b:b + BATCH]
        (HERE / "batches" / f"batch_{b // BATCH + 1:02d}.json").write_text(json.dumps(
            {"crops": [{"uid": s["uid"], "overlay": str(HERE / "overlays" / f"{s['uid']}.png")} for s in part]}, indent=1))
    print(json.dumps({"n": len(samp), "groups": len({s['split_group_id'] for s in samp}), "alloc": {f"{a}|{b}": v for (a, b), v in alloc.items()},
                      "totals": dict(tot)}, indent=1))


if __name__ == "__main__":
    main()
