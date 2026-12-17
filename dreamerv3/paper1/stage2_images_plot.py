"""Figures from stage2_images.py: one image grid per environment, and the
image error against length (moving pixels only).
  /work/DoyaU/vasilache/work/plotenv/bin/python stage2_images_plot.py DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ENVS = [('cartpole', 'Cartpole'), ('crafter', 'Crafter'),
        ('breakout', 'Breakout')]
SHOW = [1, 8, 32, 128]
ROWS = [('real', 'Real'), ('step', 'Step by\nstep'), ('jump', 'One\njump')]


def grid(d, e, title, examples=(0, 1)):
  z = np.load(f'{d}/images_{e}.npz')
  ls = z['lengths'].tolist()
  nc = len(SHOW) + 1
  fig = plt.figure(figsize=(1.32 * nc * len(examples) + 1.1, 4.55))
  outer = fig.add_gridspec(1, len(examples), left=0.075, right=0.995, top=0.82,
                           bottom=0.01, wspace=0.05)
  for xi, ex in enumerate(examples):
    gs = outer[xi].subgridspec(len(ROWS), nc, wspace=0.05, hspace=0.05)
    for r, (k, name) in enumerate(ROWS):
      for c in range(nc):
        ax = fig.add_subplot(gs[r, c])
        ax.set_xticks([])
        ax.set_yticks([])
        if c == 0 and r > 0:
          ax.axis('off')
        else:
          im = z['start'][ex] if c == 0 else z[k][ex][ls.index(SHOW[c - 1])]
          ax.imshow(im[..., 0] if im.shape[-1] == 1 else im, cmap='gray',
                    vmin=0, vmax=255, interpolation='nearest')
        if r == 0:
          ax.set_title('start' if c == 0 else f'+{SHOW[c - 1]}', fontsize=14)
        if xi == 0 and c == 0:
          ax.text(-0.12, 0.5, name, transform=ax.transAxes, fontsize=14,
                  ha='right', va='center')
  fig.suptitle(title, fontsize=17, y=0.985)
  fig.savefig(f'{d}/images_{e}.png', dpi=150, facecolor='white')
  plt.close(fig)


def curves(d, envs):
  fig, axs = plt.subplots(1, len(envs), figsize=(4.8 * len(envs), 4.9))
  for ax, (e, title) in zip(axs, envs):
    R = json.load(open(f'{d}/images_{e}.json'))['L']
    xs = [int(L) for L in R]
    for k, st, c, name in (
        ('stay', '^:', '#999999', 'assume nothing changes'),
        ('step', 'o-', '#0072B2', 'step by step'),
        ('step_mean', 'o--', '#56B4E9', 'step by step, mean of 8 rollouts'),
        ('jump', 'D-', '#D55E00', 'one jump'),
        ('post', 's:', '#009E73', 'decoder on the real end state')):
      ax.plot(xs, [R[str(L)]['moving'][k] for L in xs], st, c=c, label=name,
              ms=5, lw=2.4 if k == 'jump' else 1.8)
    try:
      ax.set_xscale('log', base=2)
    except (TypeError, ValueError):
      ax.set_xscale('log', basex=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '64', '128'])
    ax.set_ylim(bottom=0)
    ax.axvline(8, c='k', lw=0.8, ls=':')
    ax.set_title(title, fontsize=17)
    ax.set_xlabel('steps ahead', fontsize=15)
    ax.tick_params(labelsize=13)
    print(title, {L: [round(R[str(L)][m]['jump'] / R[str(L)][m][b], 2)
                      for m in ('moving', 'all') for b in ('step', 'step_mean')]
                  for L in (1, 2, 4, 8, 16, 32, 64, 128)},
          'moving share', R['8']['moving_share'])
  axs[0].set_ylabel('image error on moving pixels', fontsize=14)
  h, l = axs[0].get_legend_handles_labels()
  fig.tight_layout(rect=(0, 0, 1, 0.86))
  fig.legend(h, l, loc='upper center', ncol=3, fontsize=13, frameon=False)
  fig.savefig(f'{d}/images_error.png', dpi=150, facecolor='white')


if __name__ == '__main__':
  D = sys.argv[1]
  have = [x for x in ENVS if os.path.exists(f'{D}/images_{x[0]}.npz')]
  for e, t in have:
    grid(D, e, t)
  curves(D, have)
