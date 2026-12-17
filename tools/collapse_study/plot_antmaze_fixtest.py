"""Ant Maze M: score and maze coverage for every run we have, vs the Director paper.

Before the 12-16 fixes (og h1401/h1404, ours h1392/h1386/h1389), after the fixes with
gradient-trained worker (fix test 2: og+bp h2022/h2024, ours+bp h2023/h2025,
ours+bp automatic exploration h2026/h2027), plus the jumpy session's plain
DreamerV3 data run (h2232) as a flat reference.
  /work/DoyaU/vasilache/work/plotenv/bin/python tools/collapse_study/plot_antmaze_fixtest.py
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figs import figdir  # noqa

ROOTS = ['/work/DoyaU/vasilache/work', '/bucket/DoyaU/vasilache/bucket/results/dreamerv3']
PUB = '/apps/unit/DoyaU/vasilache/apps/code/26_04_HRL-paper/figures/motivation/director_published/fig4_antmaze.csv'
BW, XMAX = 2e5, 4e6

# label, colour, line style, marker, run ids
ARMS = [
  ('Director (DreamerV3 backbone), before fixes', '#E69F00', (0, (5, 2.5)), 'o', ['h1401', 'h1404']),
  ('our agent, before fixes', '#56B4E9', (0, (5, 2.5)), 's', ['h1392', 'h1386', 'h1389']),
  ('Director (DreamerV3 backbone) + gradient worker', '#D55E00', '-', 'o', ['h2022', 'h2024']),
  ('our agent + gradient worker', '#0072B2', '-', 's', ['h2023', 'h2025']),
  ('our agent + gradient worker, automatic exploration', '#009E73', '-', '^', ['h2026', 'h2027']),
  ('DreamerV3 (flat)', '#7F7F7F', (0, (1.5, 1.5)), 'D', ['h2232']),
]


def find(h):
  for r in ROOTS:
    g = glob.glob(f'{r}/{h}_*')
    if g:
      return g[0]


def read(d):
  sc, cov = [], []
  for line in open(f'{d}/logdir/metrics.jsonl'):
    try:
      r = json.loads(line)
    except ValueError:
      continue
    if r.get('episode/score') is not None:
      sc.append((r['step'], r['episode/score']))
    if r.get('epstats/log/coverage/max') is not None:
      cov.append((r['step'], r['epstats/log/coverage/max']))
  return np.array(sc), np.array(cov)


def binned(a):
  edges = np.arange(0, XMAX + BW, BW)
  out = np.full(len(edges) - 1, np.nan)
  if not len(a):
    return out
  for i in range(len(out)):
    m = (a[:, 0] >= edges[i]) & (a[:, 0] < edges[i + 1])
    if m.any():
      out[i] = a[m, 1].mean()
  return out


x = (np.arange(0, XMAX, BW) + BW / 2) / 1e6
fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
pub = np.array([[float(r['step']), float(r['mean']), float(r['lo']), float(r['hi'])]
                for r in csv.DictReader(open(PUB)) if r['figure_panel'] == 'Ant Maze M'])
ax = axes[0]
ax.fill_between(pub[:, 0] / 1e6, np.maximum(pub[:, 2], 0), pub[:, 3], color='#000000', lw=0, alpha=0.08)
ax.plot(pub[:, 0] / 1e6, pub[:, 1], color='#000000', lw=2.6, ls=(0, (1, 1.5)), label='Director (paper, 5 seeds)')
for label, c, ls, mk, ids in ARMS:
  ds = [d for d in (find(h) for h in ids) if d]
  data = [read(d) for d in ds]
  for k, ax in enumerate(axes):
    st = np.stack([binned(dd[k]) for dd in data])
    with np.errstate(all='ignore'):
      m = np.nanmean(st, 0)
    n = len(ds)
    ax.plot(x, m, color=c, ls=ls, lw=2.4, marker=mk, markevery=3, ms=6,
            label=f'{label} ({n} seed{"s" if n > 1 else ""})' if k == 0 else None)
for ax, t, yl in zip(axes, ['Ant Maze M: score', 'Ant Maze M: maze cells visited per episode'],
                     ['episode return', 'cells visited']):
  ax.set_title(t, fontsize=17); ax.set_ylabel(yl, fontsize=15)
  ax.set_xlim(0, 4); ax.set_ylim(bottom=0); ax.tick_params(labelsize=13)
  ax.grid(color='#d5d5d2', lw=0.7); ax.set_axisbelow(True)
axes[1].axhline(4, color='#7F7F7F', lw=1.2)
axes[1].text(3.95, 4.2, 'random policy', ha='right', va='bottom', fontsize=12, color='#555555')
fig.text(0.5, 0.215, 'environment steps (millions), 200k bins, mean over seeds', ha='center', fontsize=15)
fig.legend(loc='lower center', ncol=2, frameon=False, fontsize=13, handlelength=4)
fig.tight_layout(rect=(0, 0.24, 1, 1), w_pad=2.5)
out = figdir('antmaze') + '/antmaze_m_fixtest'
fig.savefig(out + '.png', dpi=200, facecolor='white'); fig.savefig(out + '.pdf')
print(out + '.png')
