"""Figure: flip trajectories of downstream measures and sleepy arm-count series, all methods."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import OUT, METHODS
C = {'ours': 'k', 'keypoint_rcnn': '#1f77b4', 'yolo_pose': '#2ca02c', 'dlc': '#9467bd', 'sleap': '#ff7f0e',
     'armseg': '#8c564b', 'classical': '#bbbbbb'}
fl = np.load(OUT / 'results' / 'series_flip_i2.npz'); sl = np.load(OUT / 'results' / 'series_sleepy_t04A.npz')
rows = [('n', 'arm count'), ('fold_asym_cons', 'fold asymmetry (src px,\nconsensus origin)'),
        ('len_iqr', 'arm-length IQR (src px)'), ('curv_med_s8', 'median curvature\n(rad/src px, sigma 8)')]
fig, ax = plt.subplots(len(rows), 2, figsize=(12, 9), sharex='col')
for r, (k, lab) in enumerate(rows):
    for j, (S, name) in enumerate([(fl, 'flip_i2 (2 fps)'), (sl, 'sleepy_t04A (1 fps)')]):
        a = ax[r, j]
        for m in METHODS[::-1]:
            a.plot(S['time_s'] - S['time_s'][0], S[f'{m}__{k}'], color=C[m], lw=1.6 if m == 'ours' else 0.8,
                   label=m, zorder=3 if m == 'ours' else 2)
        if r == 0: a.set_title(name)
        if j == 0: a.set_ylabel(lab)
ax[-1, 0].set_xlabel('time (s)'); ax[-1, 1].set_xlabel('time (s)')
ax[0, 1].legend(ncol=4, fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'figs' / 'clip_series.png', dpi=130)
