#!/usr/bin/env python3
"""Analyse the AI-judge feasibility run (H9 val crops, two Opus judges per crop).

    python analyse.py        # writes results.json and examples/*.png

Inputs: truth.json (GT verdicts from build.py), judgements.json (raw judge output),
data/val.jsonl + readout/val_preds_h9.json (to rescore F1 after dropping arms).
"""
import json, math, os, sys, re, random
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, "$DSN_REPO/CORE")
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402

REJ = {"not_an_arm", "duplicate", "wrong_path"}
SCALE, HEAD = 2, 44
rng = np.random.default_rng(20261126)
NBOOT = 4000

truth = json.load(open(HERE / "truth.json"))["crops"]
judg = json.load(open(HERE / "judgements.json"))
J = {1: {}, 2: {}}
for rec in judg:
    for c in rec["result"]["crops"]:
        J[rec["judge"]][c["uid"]] = c
judged = sorted(set(J[1]) & set(J[2]))
all_uids = list(truth)
rows = {}
for l in open(ROOT / "data" / "val.jsonl"):
    r = json.loads(l)
    if r["uid"] in truth:
        rows[r["uid"]] = r
preds = json.load(open(ROOT / "ours_hc" / "readout" / "val_preds_h9.json"))


def dec_arms(uid):
    raw = [np.asarray(a, np.float32).reshape(-1, 2) for a in preds[uid]]
    return raw


# ---------- per-arm table ----------
arms = []   # one row per (uid, arm number)
for uid in judged:
    t = truth[uid]
    v1 = {a["id"]: a for a in J[1][uid]["arms"]}
    v2 = {a["id"]: a for a in J[2][uid]["arms"]}
    assert len(v1) == t["n_pred"] == len(v2), (uid, len(v1), len(v2), t["n_pred"])
    for n in range(1, t["n_pred"] + 1):
        g8 = t["tol8"]["arms"][str(n)]["verdict"]; g4 = t["tol4"]["arms"][str(n)]["verdict"]
        arms.append(dict(uid=uid, n=n, gt8=g8, gt4=g4, keep8=g8 == "TP", keep4=g4 == "TP",
                         v1=v1[n]["verdict"], c1=float(v1[n]["confidence"]),
                         v2=v2[n]["verdict"], c2=float(v2[n]["confidence"]),
                         chamfer=t["tol8"]["arms"][str(n)]["chamfer_px"],
                         fam=t["source_family"], bin=t["arm_bin"]))


def rule_reject(a, rule, thr=0.0, strict=False):
    rs = REJ | ({"partly_correct"} if strict else set())
    r1 = a["v1"] in rs and a["c1"] >= thr
    r2 = a["v2"] in rs and a["c2"] >= thr
    return {"J1": r1, "J2": r2, "AND": r1 and r2, "OR": r1 or r2}[rule]


def confusion(rule, thr=0.0, strict=False, key="keep8", sub=None):
    tp = fp = fn = tn = 0
    for a in (sub if sub is not None else arms):
        rj = rule_reject(a, rule, thr, strict); bad = not a[key]
        if rj and bad: tp += 1
        elif rj and not bad: fp += 1
        elif bad: fn += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    keep_loss = fp / (fp + tn) if fp + tn else float("nan")
    return dict(rej_TP=tp, rej_FP=fp, rej_FN=fn, rej_TN=tn, n_rejected=tp + fp,
                precision_reject=prec, recall_reject=rec, good_arms_lost=keep_loss,
                accuracy=(tp + tn) / max(1, tp + fp + fn + tn))


res = {"n_crops_total": len(all_uids), "n_crops_judged": len(judged), "n_arms_judged": len(arms),
       "gt_reject_rate_8px": float(np.mean([not a["keep8"] for a in arms])),
       "gt_counts_8px": dict(Counter(a["gt8"] for a in arms)),
       "judge_verdict_counts": {"J1": dict(Counter(a["v1"] for a in arms)), "J2": dict(Counter(a["v2"] for a in arms))}}
res["confusion_8px"] = {r: confusion(r) for r in ("J1", "J2", "AND", "OR")}
res["confusion_8px_strict_partly_is_reject"] = {r: confusion(r, strict=True) for r in ("J1", "J2", "AND", "OR")}
res["confusion_4px_labels"] = {r: confusion(r, key="keep4") for r in ("J1", "J2", "AND", "OR")}
res["confusion_by_threshold"] = {f"{r}@{t}": confusion(r, t) for r in ("J1", "J2", "AND", "OR")
                                 for t in (0.0, 0.4, 0.5, 0.6, 0.7)}
# verdict x GT crosstab
xt = defaultdict(Counter)
for a in arms:
    xt[a["v1"]][a["gt8"]] += 1; xt[a["v2"]][a["gt8"]] += 1
res["verdict_vs_gt8_both_judges"] = {k: dict(v) for k, v in xt.items()}
# what the GT-rejects look like by chamfer: are judges catching the far-off ones?
far = [a for a in arms if not a["keep8"]]
res["gt_reject_caught_by_OR_vs_chamfer"] = {
    lab: (lambda s: dict(n=len(s), caught=sum(rule_reject(a, "OR") for a in s)))(
        [a for a in far if lo <= (a["chamfer"] if a["chamfer"] is not None else 1e9) < hi])
    for lab, lo, hi in (("8-12px", 8, 12), ("12-20px", 12, 20), ("20-40px", 20, 40), (">40px", 40, 1e12))}
# among GT duplicates vs other FPs
res["gt_reject_caught_by_OR_by_type"] = {
    g: dict(n=sum(a["gt8"] == g for a in arms), caught=sum(a["gt8"] == g and rule_reject(a, "OR") for a in arms))
    for g in ("FP", "duplicate")}

# ---------- F1 after dropping ----------
def crop_counts(uid, drop_numbers, tol):
    t = truth[uid]
    raw = dec_arms(uid)
    keep_idx = [i for i, a in enumerate(raw) if len(a) >= 2]
    num2raw = {int(k): v for k, v in t["pred_index_by_number"].items()}
    dropped = {num2raw[n] for n in drop_numbers}
    dec = [raw[i] for i in keep_idx if i not in dropped]
    gt = [np.asarray(g, np.float32) for g in rows[uid]["arms_gt"]]
    m = match_arms(dec, gt, tol)
    return m["tp"], m["fp"], m["fn"]


def policy_drops(policy, uid, tol_key="keep8"):
    if uid not in J[1] or uid not in J[2]:
        return set()
    if policy == "none":
        return set()
    sub = [a for a in arms if a["uid"] == uid]
    if policy == "oracle":
        return {a["n"] for a in sub if not a[tol_key]}
    rule, thr, strict = policy
    return {a["n"] for a in sub if rule_reject(a, rule, thr, strict)}


def f1(tp, fp, fn):
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return 2 * p * r / max(p + r, 1e-12), p, r


policies = {"none": "none", "J1": ("J1", 0.0, False), "J2": ("J2", 0.0, False),
            "AND": ("AND", 0.0, False), "OR": ("OR", 0.0, False),
            "OR@0.5": ("OR", 0.5, False), "AND@0.5": ("AND", 0.5, False),
            "OR_strict": ("OR", 0.0, True), "oracle8": "oracle", "oracle4": "oracle"}
counts = {}   # (policy, tol) -> array [n_crops, 3]
for tol in (8.0, 4.0):
    for name, pol in policies.items():
        key = "keep4" if name == "oracle4" else "keep8"
        counts[(name, tol)] = np.array([crop_counts(u, policy_drops(pol, u, key), tol) for u in all_uids])
# sanity: baseline equals truth.json
for tol, tag in ((8.0, "tol8"), (4.0, "tol4")):
    base = counts[("none", tol)]
    exp = np.array([[truth[u][tag]["tp"], truth[u][tag]["fp"], truth[u][tag]["fn"]] for u in all_uids])
    assert (base == exp).all(), tag

judged_mask = np.array([u in J[1] for u in all_uids])
idx_boot = rng.integers(0, len(all_uids), size=(NBOOT, len(all_uids)))
idx_boot_j = np.flatnonzero(judged_mask)[rng.integers(0, judged_mask.sum(), size=(NBOOT, judged_mask.sum()))]


def boot_delta(a, b, idx):
    sa = a[idx].sum(1); sb = b[idx].sum(1)
    fa = np.array([f1(*x)[0] for x in sa]); fb = np.array([f1(*x)[0] for x in sb])
    d = fb - fa
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


f1tab = {}
for tol in (8.0, 4.0):
    base = counts[("none", tol)]
    for name in policies:
        c = counts[(name, tol)]
        for scope, mask, idx in (("all120", np.ones(len(all_uids), bool), idx_boot), ("judged110", judged_mask, idx_boot_j)):
            tp, fp, fn = c[mask].sum(0); F, P, R = f1(tp, fp, fn)
            Fb = f1(*base[mask].sum(0))[0]
            lo, hi, pneg = boot_delta(base, c, idx)
            f1tab[f"{scope}|{int(tol)}px|{name}"] = dict(tp=int(tp), fp=int(fp), fn=int(fn), f1=F, precision=P, recall=R,
                                                         delta_f1=F - Fb, delta_ci95=[lo, hi], p_delta_le0=pneg)
res["f1_after_filtering"] = f1tab

# ---------- missed arms ----------
def parse_pts(s):
    pts = []
    for part in (s or "").split(";"):
        m = re.findall(r"-?\d+(?:\.\d+)?", part)
        if len(m) >= 2:
            pts.append((float(m[0]), float(m[1])))
    return pts


def greedy_hits(P, G, r):
    pairs = sorted((math.dist(p, g), i, j) for i, p in enumerate(P) for j, g in enumerate(G))
    ui, uj, hits = set(), set(), 0
    for d, i, j in pairs:
        if d <= r and i not in ui and j not in uj:
            ui.add(i); uj.add(j); hits += 1
    return hits


miss = {}
for jn in (1, 2):
    xs, ys, ys_unc = [], [], []
    hit = {"header": [0, 0, 0], "noheader": [0, 0, 0], "any_gt_tip_header": [0, 0], "any_gt_tip_noheader": [0, 0]}
    for uid in judged:
        t = truth[uid]; jj = J[jn][uid]
        xs.append(int(jj["missed_arms"])); ys.append(t["tol8"]["n_missed"])
        ys_unc.append(sum(1 for m in t["tol8"]["missed"] if (m["nearest_pred_chamfer_px"] or 1e9) > 20))
        P = parse_pts(jj.get("missed_tip_points_1024px", ""))
        G_h = [tuple(m["tip_xy_overlay"]) for m in t["tol8"]["missed"]]
        G_n = [(x, y - HEAD) for x, y in G_h]
        allg = [np.asarray(g)[-1] * SCALE for g in rows[uid]["arms_gt"]]
        for tag, G, off in (("header", G_h, HEAD), ("noheader", G_n, 0)):
            hit[tag][0] += greedy_hits(P, G, 30); hit[tag][1] += len(P); hit[tag][2] += len(G)
            hit[f"any_gt_tip_{tag}"][0] += greedy_hits(P, [(g[0], g[1] + off) for g in allg], 30)
            hit[f"any_gt_tip_{tag}"][1] += len(P)
    xs, ys, ys_unc = map(np.array, (xs, ys, ys_unc))
    miss[f"J{jn}"] = dict(
        judge_total=int(xs.sum()), gt_missed_total=int(ys.sum()), gt_uncovered_total=int(ys_unc.sum()),
        pearson_vs_gt_missed=float(np.corrcoef(xs, ys)[0, 1]), mae_vs_gt_missed=float(np.abs(xs - ys).mean()),
        pearson_vs_gt_uncovered20=float(np.corrcoef(xs, ys_unc)[0, 1]), mae_vs_uncovered20=float(np.abs(xs - ys_unc).mean()),
        crops_judge_says_0_but_gt_missed=int(((xs == 0) & (ys > 0)).sum()), crops_gt_missed_gt0=int((ys > 0).sum()),
        tips_within30_header=dict(hits=hit["header"][0], judge_points=hit["header"][1], gt_missed=hit["header"][2],
                                  precision=hit["header"][0] / max(1, hit["header"][1]), recall=hit["header"][0] / max(1, hit["header"][2])),
        tips_within30_noheader=dict(hits=hit["noheader"][0], judge_points=hit["noheader"][1],
                                    precision=hit["noheader"][0] / max(1, hit["noheader"][1]), recall=hit["noheader"][0] / max(1, hit["noheader"][2])),
        points_near_any_gt_tip_header=hit["any_gt_tip_header"][0] / max(1, hit["any_gt_tip_header"][1]),
        points_near_any_gt_tip_noheader=hit["any_gt_tip_noheader"][0] / max(1, hit["any_gt_tip_noheader"][1]))
res["missed_arms"] = miss

# ---------- inter-judge agreement ----------
def kappa(a, b):
    labs = sorted(set(a) | set(b)); n = len(a)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan"), float(po)


bin1 = [a["v1"] in REJ for a in arms]; bin2 = [a["v2"] in REJ for a in arms]
k_bin, po_bin = kappa(bin1, bin2)
k5, po5 = kappa([a["v1"] for a in arms], [a["v2"] for a in arms])
m1 = [min(3, int(J[1][u]["missed_arms"])) for u in judged]; m2 = [min(3, int(J[2][u]["missed_arms"])) for u in judged]
km, pom = kappa(m1, m2)
# kappa of each judge vs GT for reference
kg1 = kappa(bin1, [not a["keep8"] for a in arms]); kg2 = kappa(bin2, [not a["keep8"] for a in arms])
res["agreement"] = dict(kappa_keep_reject=k_bin, raw_agree_keep_reject=po_bin, kappa_5class=k5, raw_agree_5class=po5,
                        kappa_missed_count_capped3=km, raw_agree_missed=pom,
                        pearson_missed_counts=float(np.corrcoef([int(J[1][u]["missed_arms"]) for u in judged],
                                                                [int(J[2][u]["missed_arms"]) for u in judged])[0, 1]),
                        kappa_J1_vs_gt=kg1[0], kappa_J2_vs_gt=kg2[0],
                        acc_when_judges_agree=float(np.mean([(x == (not a["keep8"])) for x, y, a in zip(bin1, bin2, arms) if x == y])),
                        n_agree=int(sum(x == y for x, y in zip(bin1, bin2))))

# ---------- failure breakdown ----------
def quality(uid):
    s = (J[1][uid]["image_quality"] + " " + J[2][uid]["image_quality"]).lower()
    if "crowd" in s: return "crowded"
    if "hidden" in s or "cut off" in s or "clipped" in s: return "partly hidden"
    if "blur" in s: return "blurry"
    return "clear"


qual = {u: quality(u) for u in judged}
for a in arms:
    a["qual"] = qual[a["uid"]]
brk = {}
for field in ("qual", "bin", "fam"):
    for g in sorted({a[field] for a in arms}):
        sub = [a for a in arms if a[field] == g]
        c = confusion("OR", sub=sub); c1 = confusion("AND", sub=sub)
        brk[f"{field}={g}"] = dict(n_crops=len({a["uid"] for a in sub}), n_arms=len(sub),
                                   gt_reject_rate=float(np.mean([not a["keep8"] for a in sub])),
                                   OR_precision=c["precision_reject"], OR_recall=c["recall_reject"],
                                   OR_good_lost=c["good_arms_lost"], AND_precision=c1["precision_reject"],
                                   AND_recall=c1["recall_reject"])
res["breakdown"] = brk
res["judged_but_not_batch12_note"] = "workflow passed batch_00..batch_11 (0-based) but files are batch_01..batch_12; batch_00 does not exist so both b00 judges returned empty, batch_12 (10 crops) was never judged"
json.dump(res, open(HERE / "results.json", "w"), indent=1)

# per-crop table for example selection
per = []
for uid in judged:
    sub = [a for a in arms if a["uid"] == uid]
    per.append(dict(uid=uid, qual=qual[uid], n=len(sub), gt_rej=sum(not a["keep8"] for a in sub),
                    caught=sum((not a["keep8"]) and rule_reject(a, "OR") for a in sub),
                    false_rej=sum(a["keep8"] and rule_reject(a, "OR") for a in sub),
                    false_rej_and=sum(a["keep8"] and rule_reject(a, "AND") for a in sub),
                    missed_fp=sum((not a["keep8"]) and not rule_reject(a, "OR") for a in sub),
                    gt_missed=truth[uid]["tol8"]["n_missed"], j1m=J[1][uid]["missed_arms"], j2m=J[2][uid]["missed_arms"]))
json.dump(per, open(HERE / "per_crop.json", "w"), indent=0)
print(json.dumps({k: res[k] for k in ("n_arms_judged", "gt_reject_rate_8px", "gt_counts_8px", "confusion_8px", "agreement")}, indent=1))
