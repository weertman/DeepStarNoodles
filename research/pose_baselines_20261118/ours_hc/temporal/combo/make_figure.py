#!/usr/bin/env python3
"""One-page comparison figure -> ../comparison.png (and .pdf). Reads combo/figdata.json.
Each dot is a method's value; the bar is the paired 95% bootstrap CI of (method - raw H9), shifted onto the method's
value. Vertical line = raw H9. Filled marker = CI excludes 0. Circle = online/causal, square = offline.
Plain ink throughout; no colour (nothing here needs it)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T = Path('$CAMPAIGN/ours_hc/temporal')
D = json.load(open(T / 'combo' / 'figdata.json'))
ORDER = ['COMBO byte_hyst + RTS', 'byte_hyst', 'learned_rescorer', 'tube_hmm', 'ens_vote + byte_hyst', 'ens_vote (H9+D4)',
         'warm_start', 'smooth_gap (RTS+fill)', 'smooth RTS, raw ICP', 'smooth One Euro', 'selftrain_tc']
ORDER = [m for m in ORDER if m in D]
LABEL = {'COMBO byte_hyst + RTS': 'combination: byte_hyst + RTS', 'selftrain_tc': 'selftrain_tc (sharpened)'}
INK, GREY = '#1a1a19', '#8a8983'

PANELS = [  # (row, title, getter, lower is better?)
    ('Pseudo-video', 'Arm-count change |dn|', lambda e: e['pseudo']['count_absdiff'], True),
    ('Pseudo-video', 'Split + merge / 100', lambda e: e['pseudo']['split_merge_per100'], True),
    ('Pseudo-video', 'Tip-error jitter (px)', lambda e: e['pseudo']['err_tip_jitter_mean'], True),
    ('Pseudo-video', 'F1 @ 8 px', lambda e: e['pseudo']['F1@8'], False),
    ('Pseudo-video', 'F1 @ 4 px', lambda e: e['pseudo']['F1@4'], False),
    ('Resting star (sleepy_t04A)', 'Arm-count change |dn|', lambda e: e['clips']['sleepy_t04A']['count_absdiff'], True),
    ('Resting star (sleepy_t04A)', 'Split + merge / 100', lambda e: e['clips']['sleepy_t04A']['split_merge_per100'], True),
    ('Resting star (sleepy_t04A)', 'Tip residual (source px)', lambda e: e['clips']['sleepy_t04A']['tip_mean_srcpx'], True),
    ('Righting juvenile (flip_i2)', 'Arm-count change |dn|', lambda e: e['clips']['flip_i2']['count_absdiff'], True),
    ('Righting juvenile (flip_i2)', 'Tip residual (source px)', lambda e: e['clips']['flip_i2']['tip_mean_srcpx'], True),
]


def main():
    fig, axs = plt.subplots(2, 5, figsize=(17, 9.2), sharey=True)
    ys = list(range(len(ORDER)))[::-1]
    for ax, (row, title, get, low) in zip(axs.ravel(), PANELS):
        ref = None
        for y, m in zip(ys, ORDER):
            v = get(D[m]); ref = v['ref']
            lo, hi = ref + v['ci95'][0], ref + v['ci95'][1]
            mk = 'o' if D[m]['mode'] == 'online' else 's'
            ax.plot([lo, hi], [y, y], color=INK, lw=1.4)
            ax.plot(v['method'], y, mk, ms=6.5, mec=INK, mfc=INK if v['sig'] else 'white', mew=1.3)
        ax.axvline(ref, color=GREY, lw=1, ls='--', zorder=0)
        if title.startswith('F1 @ 4') or title.startswith('F1 @ 8'):
            ax.axvspan(ref - 0.005, ref - 0.02, color='#e9e8e3', zorder=-1, lw=0)
        ax.set_title(f'{row}\n{title}', fontsize=10.5, color=INK, loc='left')
        ax.text(0.99, 1.0, f'H9 {ref:.3f}' if ref < 1 else f'H9 {ref:.2f}', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=8.5, color=GREY)
        ax.text(0.01, 0.005, 'better ←' if low else 'better →', transform=ax.transAxes, ha='left',
                va='bottom', fontsize=8.5, color=GREY)
        ax.tick_params(labelsize=9, colors=INK)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_ylim(-0.8, len(ORDER) - 0.2)
    for ax in axs[:, 0]:
        ax.set_yticks(ys); ax.set_yticklabels([LABEL.get(m, m) for m in ORDER], fontsize=9.5)
    axs[0, 3].set_xlim(0.805, 0.84); axs[0, 4].set_xlim(0.62, 0.65)
    fig.text(0.01, 0.01,
             'Dot = method value. Bar = paired 95% bootstrap CI of (method − raw H9), drawn around the method value '
             '(pseudo-video: by split group, 160 sequences; clips: 20/30-transition blocks). Dashed line = raw H9. '
             'Filled = CI excludes 0. Circle = online, square = offline. Shaded band on F1 = harness LOSS zone (drop > 0.005).',
             fontsize=8.5, color=INK, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(T / 'comparison.png', dpi=150)
    fig.savefig(T / 'combo' / 'comparison.pdf')
    print('wrote', T / 'comparison.png')


if __name__ == '__main__':
    main()
