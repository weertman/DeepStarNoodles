#!/usr/bin/env python3
"""Four-panel summary of the geometric-fidelity lens (test split; common subset where noted)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = Path('$CAMPAIGN/analysis/geometric_fidelity')
R = json.load(open(OUT / 'results.json'))['test']
GPU = ['ours', 'keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg']
COL = dict(ours='#111111', keypoint_rcnn='#1f77b4', yolo_pose='#2ca02c', sleap='#9467bd', dlc='#ff7f0e', armseg='#8c564b', classical='#999999')
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
tols = [float(t) for t in R['tolerance_f1']]
for m in GPU + ['classical']:
    ax[0].plot(tols, [R['tolerance_f1'][f'{t:g}']['f1'][m] for t in tols], 'o-', color=COL[m], lw=2 if m == 'ours' else 1, ms=3, label=m)
ax[0].set(xlabel='Chamfer tolerance (px)', ylabel='F1', title='F1 vs matching tolerance'); ax[0].legend(fontsize=7, frameon=False)
x = (np.arange(10) + 0.5) / 10
for m in GPU:
    if m == 'ours':
        y = [R['profile_common'][f'prof_d{b}']['keypoint_rcnn']['ours'] for b in range(10)]
    else:
        y = [R['profile_common'][f'prof_d{b}'][m]['method'] for b in range(10)]
    ax[1].plot(x, y, 'o-', color=COL[m], lw=2 if m == 'ours' else 1, ms=3)
ax[1].set(xlabel='position along GT arm (base 0, tip 1)', ylabel='mean GT-to-trace distance (px)', title='Lateral error along the arm (common arms)')
keys = [('base_reach5', 'base reach'), ('tip_reach5', 'tip reach'), ('tip_end5_aw', 'tip end'), ('tip_short5', 'tip short'), ('tip_over5', 'tip over')]
w = 0.13
for i, m in enumerate(GPU):
    vals = [R['metrics'][k]['common']['keypoint_rcnn']['ours'] if m == 'ours' else R['metrics'][k]['common'][m]['method'] for k, _ in keys]
    ax[2].bar(np.arange(len(keys)) + (i - 2.5) * w, vals, w, color=COL[m])
ax[2].set_xticks(np.arange(len(keys))); ax[2].set_xticklabels([n for _, n in keys], fontsize=8)
ax[2].set(ylabel='fraction of common arms (5 px)', title='Ends of the trace (common arms)')
lv = ['<60', '60-100', '100-140', '>=140']
for m in GPU + ['classical']:
    ax[3].plot(range(4), [R['recall_by_len']['hit8'][l]['recall'][m] for l in lv], 'o-', color=COL[m], lw=2 if m == 'ours' else 1, ms=3)
ax[3].set_xticks(range(4)); ax[3].set_xticklabels(lv)
ax[3].set(xlabel='GT arm length (px)', ylabel='recall (8 px)', title='Recall by arm length')
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'geometric_fidelity_summary.png', dpi=150)
