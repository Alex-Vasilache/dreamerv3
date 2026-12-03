"""Learning curves + score table for the 11-30..12-03 manager tests vs the recipe.

  /work/DoyaU/vasilache/work/plotenv/bin/python tools/collapse_study/plot_tests_1203.py
Writes PNG/PDF to /work/DoyaU/vasilache/work/collapse_figs/tests_1203/.
"""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B = '/bucket/DoyaU/vasilache/bucket/results/dreamerv3'
OUT = '/work/DoyaU/vasilache/work/collapse_figs/tests_1203'
REC = ('director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-'
       'goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch')
# (label, config suffix after the recipe ('' = recipe), colour) - Okabe-Ito
ARMS = [
    ('recipe (done cap 8 + US-SOM)', '', '#0072B2'),
    ('memory (5 goals)', '-mgr_hist5', '#999999'),
    ('soft mask', '-mgr_attn8', '#CC79A7'),
    ('instruction 1x8', '-mgr_instr8', '#E69F00'),
    ('instruction 1x8 weak', '-mgr_instr8_c02', '#F0E442'),
    ('instruction 2x8 weak', '-mgr_instr8x2_c02', '#56B4E9'),
    ('abstain', '-mgr_abstain', '#D55E00'),
    ('novelty spread +-4', '-mgr_expl_win4', '#009E73'),
]
TASKS = [('pinpad_six', 'Pin pad six'), ('dmc_cheetah_run', 'Cheetah run')]
BIN = 100_000


def runs(task, suffix):
  pat = f'{B}/h*_{task}_{REC}{suffix}_s*'
  out = []
  for d in sorted(glob.glob(pat)):
    m = re.match(r'.*/(h\d+)_', d)
    f = f'{d}/logdir/metrics.jsonl'
    if not os.path.exists(f):
      continue
    sc = []
    for line in open(f):
      try:
        r = json.loads(line)
      except Exception:
        continue
      if 'episode/score' in r:
        sc.append((r['step'], r['episode/score']))
    if sc and sc[-1][0] > 3.5e6:
      out.append((m.group(1), np.array(sc)))
  return out


def curve(sc):
  edges = np.arange(0, 4_000_001, BIN)
  y = np.full(len(edges) - 1, np.nan)
  for i in range(len(edges) - 1):
    w = sc[(sc[:, 0] >= edges[i]) & (sc[:, 0] < edges[i + 1]), 1]
    if len(w):
      y[i] = w.mean()
  return (edges[:-1] + BIN / 2) / 1e6, y


def late(sc):
  return sc[sc[:, 0] > sc[-1, 0] - 500_000, 1].mean()


plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17,
                     'axes.labelsize': 15, 'legend.fontsize': 13,
                     'xtick.labelsize': 14, 'ytick.labelsize': 14})
os.makedirs(OUT, exist_ok=True)
data = {t: {a[0]: runs(t, a[1]) for a in ARMS} for t, _ in TASKS}

fig, axes = plt.subplots(2, 1, figsize=(11, 11))
for ax, (t, tname) in zip(axes, TASKS):
  for label, _, col in ARMS:
    rs = data[t][label]
    if not rs:
      continue
    ys = np.array([curve(sc)[1] for _, sc in rs])
    x = curve(rs[0][1])[0]
    mu = np.nanmean(ys, 0)
    se = np.nanstd(ys, 0) / np.sqrt(len(rs))
    lw = 3.5 if label.startswith('recipe') else 2
    ax.plot(x, mu, color=col, lw=lw, label=f'{label} (n={len(rs)})')
    ax.fill_between(x, mu - se, mu + se, color=col, alpha=0.15)
  ax.set_title(tname)
  ax.set_xlabel('env steps (M)')
  ax.set_ylabel('episode score')
  ax.grid(alpha=0.3)
axes[0].legend(loc='upper left', ncol=2, frameon=False)
fig.tight_layout()
for ext in ('png', 'pdf'):
  fig.savefig(f'{OUT}/curves.{ext}', dpi=200)

# per-seed late scores (dots) + mean bar
fig, axes = plt.subplots(2, 1, figsize=(11, 10))
for ax, (t, tname) in zip(axes, TASKS):
  labs = [a for a in ARMS if data[t][a[0]]]
  for i, (label, _, col) in enumerate(labs):
    v = np.array([late(sc) for _, sc in data[t][label]])
    ax.bar(i, v.mean(), color=col, alpha=0.5, width=0.7)
    ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v,
               color=col, edgecolor='k', s=60, zorder=3)
  ax.set_xticks(range(len(labs)))
  ax.set_xticklabels([l[0].replace(' (done cap 8 + US-SOM)', '') for l in labs],
                     rotation=25, ha='right')
  ax.set_title(f'{tname}: last 500k mean per seed')
  ax.grid(alpha=0.3, axis='y')
fig.tight_layout()
for ext in ('png', 'pdf'):
  fig.savefig(f'{OUT}/late_scores.{ext}', dpi=200)

print('| arm | pin pad six solved | pin pad six late (per seed) | cheetah mean ± sd | cheetah per seed |')
print('|---|---|---|---|---|')
for label, _, _ in ARMS:
  p = data['pinpad_six'][label]
  c = data['dmc_cheetah_run'][label]
  pv = [late(sc) for _, sc in p]
  cv = [late(sc) for _, sc in c]
  ps = f'{sum(v > 50 for v in pv)}/{len(pv)}' if pv else '-'
  pl = ', '.join(f'{v:.0f}' for v in pv) or '-'
  cs = f'{np.mean(cv):.0f} ± {np.std(cv):.0f}' if cv else '-'
  cl = ', '.join(f'{v:.0f}' for v in cv) or '-'
  print(f'| {label} | {ps} | {pl} | {cs} | {cl} |')
print(OUT)
