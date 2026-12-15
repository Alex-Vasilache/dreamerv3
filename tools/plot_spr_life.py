"""Learning curves for spr_life runs (AFFECT_PLAN.md Stages 1-2).

  python tools/plot_spr_life.py OUT.png 'label=glob' ['label=glob' ...]

Each glob matches run dirs (seeds); curves are the mean over seeds of the
per-run curve (epstats rows, smoothed over `--smooth` rows), with a +-1 std
band. Panels: life length, charges per life, matings per life, score.
Runs with /work/plotenv/bin/python (dreamerv3_env's matplotlib is broken).
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STYLES = [
    dict(color='#000000', marker='o', ls='-', mfc='#000000'),
    dict(color='#E69F00', marker='s', ls='--', mfc='#E69F00'),
    dict(color='#0072B2', marker='D', ls='-', mfc='#0072B2'),
    dict(color='#56B4E9', marker='^', ls=':', mfc='white'),
    dict(color='#888888', marker='v', ls='-.', mfc='#888888'),
    dict(color='#888888', marker='v', ls=':', mfc='white'),
]
PANELS = [
    ('epstats/log/age_s/max', 'life length (s)'),
    ('epstats/log/charges/max', 'charges per life'),
    ('epstats/log/theta_deg/avg', 'mean tilt (deg; bumpers -6.9 / +9.2)'),
    ('episode/score', 'score per life'),
]


def load(run, key):
  path = os.path.join(run, 'logdir', 'metrics.jsonl')
  if not os.path.exists(path):
    path = os.path.join(run, 'metrics.jsonl')
  xs, ys = [], []
  for line in open(path):
    row = json.loads(line)
    if key in row:
      xs.append(row['step'])
      ys.append(row[key])
  return np.array(xs, float), np.array(ys, float)


def smooth(y, k):
  if len(y) < 2 or k <= 1:
    return y
  k = min(k, len(y))
  c = np.convolve(y, np.ones(k) / k, 'valid')
  head = np.array([y[:i + 1].mean() for i in range(k - 1)])
  return np.concatenate([head, c])


def main():
  p = argparse.ArgumentParser()
  p.add_argument('out')
  p.add_argument('groups', nargs='+')
  p.add_argument('--smooth', type=int, default=10)
  p.add_argument('--title', default='')
  a = p.parse_args()
  plt.rcParams.update({'font.size': 13})
  fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
  handles = []
  for gi, group in enumerate(a.groups):
    label, pattern = group.split('=', 1)
    runs = sorted(glob.glob(pattern))
    sty = STYLES[gi % len(STYLES)]
    for ax, (key, name) in zip(axes.flat, PANELS):
      curves = [load(r, key) for r in runs]
      curves = [(x, smooth(y, a.smooth)) for x, y in curves if len(x)]
      if not curves:
        continue
      end = min(x[-1] for x, _ in curves)
      grid = np.linspace(0, end, 200)
      ys = np.array([np.interp(grid, x, y) for x, y in curves])
      m, s = ys.mean(0), ys.std(0)
      h, = ax.plot(grid / 1e3, m, lw=2.4, color=sty['color'], ls=sty['ls'],
                   marker=sty['marker'], mfc=sty['mfc'], markevery=25,
                   ms=7, label=f'{label} (n={len(curves)})')
      ax.fill_between(grid / 1e3, m - s, m + s, color=sty['color'],
                      alpha=0.15, lw=0)
    handles.append(h)
  for ax, (key, name) in zip(axes.flat, PANELS):
    ax.set_title(name, fontsize=17)
    ax.grid(color='#d5d5d2', lw=0.7)
    if key not in ('episode/score', 'epstats/log/theta_deg/avg'):
      ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=13)
  for ax in axes[-1]:
    ax.set_xlabel('agent steps (thousands; 65 per s of life)', fontsize=15)
  if a.title:
    fig.suptitle(a.title, fontsize=17)
  fig.legend(handles=handles, loc='lower center', ncol=min(2, len(handles)),
             frameon=False, fontsize=14)
  fig.tight_layout(rect=(0, 0.11, 1, 0.97 if a.title else 1))
  fig.savefig(a.out, dpi=200, facecolor='white')
  fig.savefig(os.path.splitext(a.out)[0] + '.pdf', facecolor='white')
  print('wrote', a.out)


if __name__ == '__main__':
  main()
