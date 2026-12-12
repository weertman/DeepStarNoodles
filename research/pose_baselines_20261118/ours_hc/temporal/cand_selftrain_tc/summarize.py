#!/usr/bin/env python3
"""One table row per evaluated configuration (results/*/metrics.json + val.json). python summarize.py [labels...]"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CL = ["flip_i2", "sleepy_t04A", "flip_i3_R1W1", "flip_i9_R3W1", "sleepy_t04B", "sleepy_t06C"]


def f(d, k, fmt="{:.3f}"):
    v = d[k]; s = fmt.format(v["diff"]) if isinstance(v, dict) else fmt.format(v)
    return s + ("*" if isinstance(v, dict) and v.get("sig") else "")


def row(lab):
    d = HERE / "results" / lab
    m = json.loads((d / "metrics.json").read_text())
    v = json.loads((d / "val.json").read_text()) if (d / "val.json").exists() else None
    pa = m["pseudo"]["all"]; pv = m["pseudo"]["vs_ref"]
    s = f"| {lab} | " + (f"{v['8']['f1']:.4f} / {v['4']['f1']:.4f} (R {v['8']['r']:.3f}) | " if v else "- | ")
    s += f"{pa['F1@8']:.4f} ({pv['F1@8']['diff']:+.4f}{'*' if pv['F1@8']['sig'] else ''}) / {pa['F1@4']:.4f} ({pv['F1@4']['diff']:+.4f}{'*' if pv['F1@4']['sig'] else ''}) | R@8 {pa['R@8']:.3f} | "
    s += f"{pa['count_absdiff']:.3f} ({pv['count_absdiff']['diff']:+.3f}{'*' if pv['count_absdiff']['sig'] else ''}) | {pa['events_per100']:.2f} ({pv['events_per100']['diff']:+.2f}{'*' if pv['events_per100']['sig'] else ''}) | {pa['dup_blink_per100']:.2f} | "
    for c in CL:
        x = m["clips"].get(c)
        if x is None:
            s += "- | "; continue
        vr = x["vs_ref"]
        s += f"{x['count_absdiff']:.3f}{'*' if vr['count_absdiff']['sig'] else ''} / {x['events_per100']:.1f}{'*' if vr['events_per100']['sig'] else ''} | "
    return s + m["verdict"]["accuracy"] + ", " + m["verdict"]["stability"] + " |"


if __name__ == "__main__":
    labs = sys.argv[1:] or sorted(p.parent.name for p in (HERE / "results").glob("*/metrics.json"))
    print("| config | val F1@8 / F1@4 | pseudo F1@8 / F1@4 (diff vs H9) | pseudo recall | pseudo |dn| | pseudo events/100 | dup-blink | " + " | ".join(CL) + " | verdict |")
    for l in labs:
        print(row(l))
