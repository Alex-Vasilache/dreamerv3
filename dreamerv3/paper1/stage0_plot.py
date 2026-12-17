"""Stage-0 figure: probe error after L stepwise-imagined WM steps (true
actions) vs the probe on the real state (ceiling) and "stay" (pos at t).
Run with the plotting env (matplotlib):
  /work/DoyaU/vasilache/work/plotenv/bin/python stage0_plot.py DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ENVS = ['pinpad', 'cartpole', 'antmaze', 'breakout', 'crafter']
# which error column to plot, and its label
COL = {'pinpad': (0, 'distance (cells)'), 'cartpole': (1, 'pole angle (rad)'),
       'antmaze': (0, 'distance (m)'), 'breakout': (0, 'paddle x (px)'),
       'crafter': (1, 'local-view mix (TV)')}
C = {'imag': '#0072B2', 'post': '#009E73', 'stay': '#D55E00'}


def main(d):
  envs = [e for e in ENVS if os.path.exists(f'{d}/stage0_{e}.json')]
  fig, axs = plt.subplots(1, len(envs), figsize=(4.2 * len(envs), 3.8))
  axs = [axs] if len(envs) == 1 else axs
  for ax, e in zip(axs, envs):
    r = json.load(open(f'{d}/stage0_{e}.json'))
    ci, lab = COL[e]
    Ls = sorted(int(x) for x in r['openloop']['L'])
    g = lambda f: [f(r['openloop']['L'][str(L)]) for L in Ls]
    ax.plot(Ls, g(lambda v: v['mlp']['imag'][ci]), 'o-', c=C['imag'],
            label='WM stepped L times')
    ax.plot(Ls, g(lambda v: v['mlp']['post'][ci]), 's--', c=C['post'],
            label='probe on real state')
    ax.plot(Ls, g(lambda v: v['stay'][ci]), '^:', c=C['stay'],
            label='stay (state at t)')
    ax.axhline(r['probe']['mean_baseline'][list(
        r['probe']['mean_baseline'])[ci]], c='gray', lw=1, ls='-.',
        label='predict mean')
    ax.set_xscale('log', basex=2)
    ax.set_xlabel('steps ahead L', fontsize=13)
    ax.set_ylabel(lab, fontsize=13)
    ax.set_title(e, fontsize=15)
    ax.tick_params(labelsize=11)
  axs[0].legend(fontsize=10)
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig(f'{d}/stage0_summary.{ext}', dpi=200, facecolor='white')
  print(f'{d}/stage0_summary.png')


if __name__ == '__main__':
  main(sys.argv[1])
