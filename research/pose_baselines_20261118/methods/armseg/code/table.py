#!/usr/bin/env python3
"""Print a sorted table of sweep metrics: python3 table.py runs/<exp>/sweep [n]"""
import json, sys
from pathlib import Path
rows = []
for f in Path(sys.argv[1]).glob("*.metrics.json"):
    m = json.loads(f.read_text()); b = m["by_arm_count"]
    rows.append((m["f1"], f"{f.name[:-13]:42s} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.4f} g {m['group_macro_f1']:.3f} "
                 f"[{b['3-7']['f1']:.3f} {b['8-12']['f1']:.3f} {b['13+']['f1']:.3f}] ch {m['chamfer_median_px']} mae {m['arm_count_mae']}"))
for _, s in sorted(rows, reverse=True)[: int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    print(s)
