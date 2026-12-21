"""H-JEPA-style picture of what one jump is sure about, per length.

One figure per environment and example: columns = start frame, then the frame
L steps later for each L. Rows = the real frame; the real state decoded (the
display decoder's own blur); the jump from a lossless macro; the jump from the
paper's macro (M = 8). Right: error on moving pixels against L.
  /work/DoyaU/vasilache/work/plotenv/bin/python stage_fig_plot.py DIR [EX]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ENVS = ['pinpad', 'cartpole', 'antmaze', 'breakout', 'crafter']
TITLE = dict(pinpad='Pin pad', cartpole='Cartpole', antmaze='Ant Maze',
             breakout='Breakout', crafter='Crafter')
ROWS = [('true', 'real frame'), ('real', 'real state,\ndecoded'),
        ('lossless', 'jump,\nexact actions'), ('macro', 'jump,\nmacro (M=8)')]
C = dict(real='#009E73', lossless='#0072B2', macro='#D55E00')


def one(d, env, ex):
  z = np.load(f'{d}/fig_{env}.npz')
  r = json.load(open(f'{d}/fig_{env}.json'))['after']
  Ls = [int(x) for x in z['lengths']]
  fig = plt.figure(figsize=(1.75 * (len(Ls) + 1) + 5.2, 1.75 * len(ROWS) + 0.9))
  gs = fig.add_gridspec(len(ROWS), len(Ls) + 3, wspace=0.04, hspace=0.06,
                        width_ratios=[1] * (len(Ls) + 1) + [1.0, 3.0],
                        left=0.07, right=0.98, top=0.88, bottom=0.1)
  for i, (k, lab) in enumerate(ROWS):
    ax = fig.add_subplot(gs[i, 0])
    if i == 0:
      ax.imshow(z['start'][ex])
      ax.set_title('start', fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(lab, fontsize=13)
    for s in ax.spines.values():
      s.set_visible(i == 0)
    for j, L in enumerate(Ls):
      ax = fig.add_subplot(gs[i, j + 1])
      ax.imshow(z[f'{k}_{L}'][ex])
      ax.set_xticks([])
      ax.set_yticks([])
      if i == 0:
        ax.set_title(f'{L} step' + ('s' if L > 1 else ''), fontsize=14)
  ax = fig.add_subplot(gs[:, -1])
  for k, lab in ROWS[1:]:
    ax.plot(Ls, [r[str(L)][k]['moving'] for L in Ls], 'o-', c=C[k],
            label=lab.replace('\n', ' '))
  ax.set_xscale('log', base=2)
  ax.set_xticks(Ls)
  ax.set_xticklabels(Ls)
  ax.set_xlabel('jump length', fontsize=13)
  ax.set_ylabel('pixel error where the scene moves', fontsize=13)
  ax.legend(fontsize=11, frameon=False, loc='upper left')
  ax.tick_params(labelsize=12)
  fig.suptitle(f'{TITLE.get(env, env)}: what one jump can still see', fontsize=17)
  out = f'{d}/fig_{env}_ex{ex}'
  fig.savefig(out + '.png', dpi=200)
  fig.savefig(out + '.pdf')
  plt.close(fig)
  print(out + '.png')


CROWS = [('truechain', 'real frame'), ('singlechain', 'one jump'),
         ('chainchain', 'chain of\nmacros')]
CC = dict(singlechain='#0072B2', chainchain='#D55E00')


def chain(d, env, ex):
  """Second figure: macros of 8, 16, 32, 64 steps in a row vs one jump."""
  z = np.load(f'{d}/fig_{env}.npz')
  r = json.load(open(f'{d}/fig_{env}.json'))['chain']
  Ts = [int(x) for x in r]
  fig = plt.figure(figsize=(1.75 * (len(Ts) + 1) + 5.2, 1.75 * len(CROWS) + 1.1))
  gs = fig.add_gridspec(len(CROWS), len(Ts) + 3, wspace=0.04, hspace=0.06,
                        width_ratios=[1] * (len(Ts) + 1) + [1.0, 3.0],
                        left=0.07, right=0.98, top=0.83, bottom=0.13)
  prev = 0
  for i, (k, lab) in enumerate(CROWS):
    ax = fig.add_subplot(gs[i, 0])
    if i == 0:
      ax.imshow(z['start'][ex])
      ax.set_title('start', fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(lab, fontsize=13)
    for s in ax.spines.values():
      s.set_visible(i == 0)
    for j, T in enumerate(Ts):
      ax = fig.add_subplot(gs[i, j + 1])
      ax.imshow(z[f'{k}_{T}'][ex])
      ax.set_xticks([])
      ax.set_yticks([])
      if i == 0:
        ax.set_title(f'{T} steps\n(+{T - (Ts[j - 1] if j else 0)})', fontsize=13)
  ax = fig.add_subplot(gs[:, -1])
  for k, lab in CROWS[1:]:
    ax.plot(Ts, [r[str(T)][k[:-5]]['moving'] for T in Ts], 'o-', c=CC[k],
            label=lab.replace('\n', ' '))
  ax.set_xticks(Ts)
  ax.set_xlabel('steps from the start', fontsize=13)
  ax.set_ylabel('pixel error where the scene moves', fontsize=13)
  ax.legend(fontsize=11, frameon=False, loc='upper left')
  ax.tick_params(labelsize=12)
  fig.suptitle(f'{TITLE.get(env, env)}: a chain of macros vs one jump',
               fontsize=17)
  out = f'{d}/chain_{env}_ex{ex}'
  fig.savefig(out + '.png', dpi=200)
  fig.savefig(out + '.pdf')
  plt.close(fig)
  print(out + '.png')


def main(d, ex=None):
  for e in ENVS:
    if os.path.exists(f'{d}/fig_{e}.npz'):
      for x in ([int(ex)] if ex is not None else range(3)):
        one(d, e, x)
        if 'chain' in json.load(open(f'{d}/fig_{e}.json')):
          chain(d, e, x)


if __name__ == '__main__':
  main(*sys.argv[1:])
