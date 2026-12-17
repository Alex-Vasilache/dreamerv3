"""Stage 2/3 figure with the final readout (full z probabilities) and the final
run per environment: physical error of one jump vs stepping the world model.
  /work/DoyaU/vasilache/work/plotenv/bin/python stage2_final_plot.py OUT.png
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

P = '/work/DoyaU/vasilache/work/paper1/'
RUNS = [('Cartpole', 'cartpole', 'stage2_diag', 'angle_rad', 'pole angle error (rad)'),
        ('Crafter', 'crafter', 'stage2_diag', 'view_tv', 'error in the mix of materials'),
        ('Breakout', 'breakout', 'stage2_c3000', 'dist', 'paddle error (px)')]
LINES = [('stay', '^:', '#999999', 'assume nothing changes'),
         ('step', 'o-', '#0072B2', 'world model, step by step'),
         ('step_mean', 'o--', '#56B4E9', 'step by step, mean of 8 rollouts'),
         ('post', 's:', '#009E73', 'reader on the real end state')]


def main(out):
  fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.4))
  for ax, (title, e, d, col, lab) in zip(axs, RUNS):
    R = {k: json.load(open(f'{P}{d}/stage2_{e}_{k}_s0.json'))['L']
         for k in ('macro', 'raw')}
    g = lambda k, m: ([int(L) for L in R[k]],
                      [v['probe'][m][col] for v in R[k].values()])
    for m, st, c, name in LINES:
      ax.plot(*g('macro', m), st, c=c, label=name, ms=5, lw=1.8)
    ax.plot(*g('macro', 'jump_soft_z'), 'D-', c='#D55E00', lw=2.6, ms=6,
            label='one jump, macro')
    ax.plot(*g('raw', 'jump_soft_z'), 'D-', c='#E69F00', lw=2.6, ms=6,
            label='one jump, exact actions (up to 8)')
    try:
      ax.set_xscale('log', base=2)
    except (TypeError, ValueError):
      ax.set_xscale('log', basex=2)
    ax.set_yscale('log')
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '64', '128'])
    ticks = {'cartpole': [.002, .01, .05, .2, .5], 'crafter': [.1, .15, .2, .3],
             'breakout': [2, 5, 10, 20, 40]}[e]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(8, c='k', lw=0.8, ls=':')
    ax.set_title(title, fontsize=17)
    ax.set_xlabel('steps ahead', fontsize=15)
    ax.set_ylabel(lab, fontsize=14)
    ax.tick_params(labelsize=13)
    for k in ('raw', 'macro'):
      q = {int(L): v['probe'] for L, v in R[k].items()}
      r = {L: v['jump_soft_z'][col] / v['step'][col] for L, v in q.items()}
      print(title, k, 'worst L<=8 %.3f' % max(v for L, v in r.items() if L <= 8),
            {L: round(r[L], 3) for L in (16, 32, 64, 96, 128) if L in r})
  h, l = axs[0].get_legend_handles_labels()
  fig.tight_layout(rect=(0, 0, 1, 0.87))
  fig.legend(h, l, loc='upper center', ncol=3, fontsize=13, frameon=False)
  fig.savefig(out, dpi=150, facecolor='white')
  fig.savefig(out.replace('.png', '.pdf'), facecolor='white')


if __name__ == '__main__':
  main(sys.argv[1])
