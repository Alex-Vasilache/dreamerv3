"""Stage-2/3 figure: one jump vs stepping the WM, probe error (top) and latent
error (bottom) against length. Prints the pass/fail table for L <= 8.
  /work/DoyaU/vasilache/work/plotenv/bin/python stage2_plot.py DIR [seed]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ENVS = ['pinpad', 'cartpole', 'antmaze', 'breakout', 'crafter']
COL = {'pinpad': ('dist', 'distance (cells)'),
       'cartpole': ('angle_rad', 'pole angle (rad)'),
       'antmaze': ('dist', 'distance (m)'),
       'breakout': ('dist', 'paddle x (px)'),
       'crafter': ('view_tv', 'local-view mix (TV)')}
C = dict(raw='#E69F00', macro='#D55E00', step='#0072B2', step_mean='#56B4E9',
         post='#009E73', stay='#999999')
PASS = 1.05


def load(d, e, kind, seed):
  p = f'{d}/stage2_{e}_{kind}_s{seed}.json'
  return json.load(open(p)) if os.path.exists(p) else None


def main(d, seed=0):
  envs = [e for e in ENVS if load(d, e, 'raw', seed)]
  fig, axs = plt.subplots(2, len(envs), figsize=(4.6 * len(envs), 7.6),
                          squeeze=False)
  for i, e in enumerate(envs):
    raw, mac = load(d, e, 'raw', seed), load(d, e, 'macro', seed)
    col, lab = COL[e]
    base = (mac or raw)['L']
    Ls = sorted(map(int, base))
    top, bot = axs[0, i], axs[1, i]
    for k, ls, name in (('step', 'o-', 'world model, L steps'),
                        ('step_mean', 'o--', 'same, mean of 8 samples'),
                        ('post', 's:', 'probe on real end state'),
                        ('stay', '^:', 'nothing changed')):
      top.plot(Ls, [base[str(L)]['probe'][k][col] for L in Ls], ls, c=C[k],
               label=name, ms=5)
      if k != 'post':
        bot.plot(Ls, [base[str(L)]['latent'][k] for L in Ls], ls, c=C[k], ms=5)
    for r, kind, name in ((mac, 'macro', 'one jump, macro code'),
                          (raw, 'raw', 'one jump, exact actions')):
      if not r:
        continue
      xs = sorted(map(int, r['L']))
      top.plot(xs, [r['L'][str(L)]['probe']['jump'][col] for L in xs], 'D-',
               c=C[kind], label=name, lw=2.2, ms=5)
      bot.plot(xs, [r['L'][str(L)]['latent']['jump'] for L in xs], 'D-',
               c=C[kind], lw=2.2, ms=5)
    top.set_title(e, fontsize=17)
    top.set_ylabel(lab, fontsize=15)
    bot.set_ylabel('latent error (std units)', fontsize=15)
    bot.set_xlabel('steps ahead L', fontsize=15)
    for ax in (top, bot):
      ax.set_xscale('log', base=2) if matplotlib.__version__ >= '3.3' else \
          ax.set_xscale('log', basex=2)
      ax.set_yscale('log')
      ax.axvline(8, c='k', lw=0.8, ls=':')
      ax.tick_params(labelsize=13)
    bot.set_ylim(bottom=1e-3)
    for kind, r in (('raw', raw), ('macro', mac)):
      if not r:
        continue
      print(f'{e} {kind}: jump / stepped WM, probe {col} (95% CI)')
      for L in sorted(map(int, r['L'])):
        q = r['L'][str(L)]['ratio']
        a, b, z = (q[f'{col}/step'], q[f'{col}/step_mean'], q['latent/step'])
        flag = ('PASS' if a[0] <= PASS else 'FAIL') if L <= 8 else ''
        print(f'  L={L:3d} {a[0]:.2f} [{a[1]:.2f},{a[2]:.2f}]  vs mean-of-8 '
              f'{b[0]:.2f}  latent {z[0]:.2f}  {flag}')
  fig.tight_layout(rect=(0, 0, 1, 0.91))
  h, l = axs[0, 0].get_legend_handles_labels()
  fig.legend(h, l, loc='upper center', ncol=3, fontsize=13, frameon=False)
  for ext in ('png', 'pdf'):
    fig.savefig(f'{d}/stage2_summary.{ext}', dpi=200, facecolor='white')
  print(f'{d}/stage2_summary.png')


if __name__ == '__main__':
  main(sys.argv[1], *map(int, sys.argv[2:3]))
