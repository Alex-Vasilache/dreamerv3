"""Latent error (mean squared error on h, in units of its variance) of one jump
and of stepping the world model, against the real state.
  /work/DoyaU/vasilache/work/plotenv/bin/python stage2_latent_plot.py OUT.png
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

P = '/work/DoyaU/vasilache/work/paper1/'
RUNS = [('Cartpole', 'cartpole', 'stage2_diag'),
        ('Crafter', 'crafter', 'stage2_diag'),
        ('Breakout', 'breakout', 'stage2_c3000')]
LINES = [('stay', '^:', '#999999', 'assume nothing changes'),
         ('step', 'o-', '#0072B2', 'step by step'),
         ('step_mean', 'o--', '#56B4E9', 'step by step, mean of 8 rollouts'),
         ('jump', 'D-', '#D55E00', 'one jump')]


def main(out):
  fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.9))
  for ax, (title, e, d) in zip(axs, RUNS):
    R = json.load(open(f'{P}{d}/stage2_{e}_macro_s0.json'))['L']
    xs = [int(L) for L in R]
    for m, st, c, name in LINES:
      ax.plot(xs, [v['latent'][m] for v in R.values()], st, c=c, label=name,
              ms=5, lw=2.6 if m == 'jump' else 1.8)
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
    print(title)
    for b in ('step', 'step_mean'):
      print('  vs', b, {L: round(v['latent']['jump'] / v['latent'][b], 2)
                        for L, v in R.items() if L != '1'})
  axs[0].set_ylabel('distance to the real state', fontsize=14)
  h, l = axs[0].get_legend_handles_labels()
  fig.tight_layout(rect=(0, 0, 1, 0.91))
  fig.legend(h, l, loc='upper center', ncol=4, fontsize=13, frameon=False)
  fig.savefig(out, dpi=150, facecolor='white')


if __name__ == '__main__':
  main(sys.argv[1])
