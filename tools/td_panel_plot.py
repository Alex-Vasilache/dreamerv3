"""Five-task panel: our recipe vs recipe + TD replay priority (b40, h1193-h1217), plus
the b41 cartpole control (recipe on current code, h1218-h1220).

  /work/DoyaU/vasilache/work/plotenv/bin/python tools/td_panel_plot.py
Prints a late-window table (3.5-4M) and saves collapse_figs/td_panel/td_panel.png/.pdf.
Unfinished runs are drawn up to where they are, but left out of the table.
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'collapse_study'))
import figs

R = ['/bucket/DoyaU/vasilache/bucket/results/dreamerv3', '/work/DoyaU/vasilache/work']
B = ('director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-'
     'goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch')
TASKS = [('pinpad_four', 'Pin pad four'), ('pinpad_five', 'Pin pad five'),
         ('dmc_cartpole_swingup', 'Cartpole swingup'), ('dmc_cheetah_run', 'Cheetah run'),
         ('dmc_hopper_hop', 'Hopper hop')]
ARMS = [('rec', B, (0, 1192), 'our agent', '#0072B2', '-'),
        ('td', B + '-replay_mgrtd', (1193, 1217), 'our agent + TD replay priority', '#D55E00', '-'),
        ('ctl', B, (1218, 1220), 'our agent, rerun on current code', '#009E73', '--')]
BIN = 2e5


def load(d):
  a = []
  for l in open(f'{d}/logdir/scores.jsonl'):
    if 'episode/score' not in l:
      continue
    try:
      x = json.loads(l)
    except ValueError:
      continue
    a.append((x['step'], x['episode/score']))
  return np.array(a) if a else np.zeros((0, 2))


def runs(task, cfg, lo, hi):
  out = []
  for root in R:
    for d in sorted(glob.glob(f'{root}/h[0-9][0-9][0-9][0-9]_{task}_{cfg}_s*')):
      n = int(os.path.basename(d)[1:5])
      if lo <= n <= hi:
        a = load(d)
        if len(a):
          out.append((os.path.basename(d)[:5], a))
  return out


def binned(a):
  b = (a[:, 0] // BIN).astype(int)
  return np.array([a[b == i, 1].mean() if (b == i).any() else np.nan for i in range(20)])


def perm_p(a, b, n=20000):
  a, b = np.asarray(a), np.asarray(b)
  d = abs(b.mean() - a.mean()); z = np.r_[a, b]; rng = np.random.default_rng(0)
  return np.mean([abs(q[len(a):].mean() - q[:len(a)].mean()) >= d - 1e-9
                  for q in (rng.permutation(z) for _ in range(n))])


plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 14})
fig, axs = plt.subplots(2, 3, figsize=(20, 11))
axs = axs.ravel()
x = (np.arange(20) + 0.5) * BIN / 1e6
rows = []
for ax, (task, name) in zip(axs, TASKS):
  late = {}
  for key, cfg, (lo, hi), label, col, ls in ARMS:
    rs = runs(task, cfg, lo, hi)
    if not rs:
      continue
    cs = np.array([binned(a) for _, a in rs])
    for c in cs:
      ax.plot(x, c, color=col, lw=0.8, alpha=0.35, ls=ls)
    m = np.nanmean(cs, 0)
    ax.plot(x, m, color=col, lw=3, ls=ls, label=f'{label} (n={len(rs)})')
    late[key] = [a[(a[:, 0] >= 3.5e6) & (a[:, 0] < 4e6), 1].mean()
                 for _, a in rs if a[:, 0].max() >= 3.95e6]
  ax.set_title(name)
  ax.set_xlim(0, 4); ax.grid(alpha=0.3)
  ax.set_xlabel('env steps (M)')
  ax.legend(loc='lower right', fontsize=11)
  r, t = late.get('rec', []), late.get('td', [])
  rows.append((name, r, t, late.get('ctl', [])))
axs[0].set_ylabel('episode return'); axs[3].set_ylabel('episode return')

# panel 6: change of the late mean vs our agent
ax = axs[5]
for i, (name, r, t, c) in enumerate(rows):
  if not r or not t:
    continue
  d = 100 * (np.mean(t) - np.mean(r)) / np.mean(r)
  se = 100 * np.sqrt(np.var(t, ddof=1) / len(t) + np.var(r, ddof=1) / len(r)) / np.mean(r)
  ax.barh(i, d, xerr=se, color='#D55E00', capsize=5)
  ax.text(d + (se + 2) * np.sign(d or 1), i, f'{d:+.0f}%', va='center',
          ha='left' if d >= 0 else 'right', fontsize=13)
ax.axvline(0, color='k', lw=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis(); ax.set_xlim(-45, 60)
ax.set_xlabel('TD vs our agent, return 3.5-4M (%)')
ax.set_title('Change from TD replay priority')
ax.grid(alpha=0.3, axis='x')
fig.tight_layout()
out = figs.figdir('td_panel')
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}/td_panel.{ext}', dpi=200)
print(f'{out}/td_panel.png')

print(f"{'task':18s} {'ours':>11s} {'ours+TD':>11s} {'diff':>6s} {'p':>5s} {'rerun ours':>11s}")
for name, r, t, c in rows:
  f = lambda v: f'{np.mean(v):5.0f} (n={len(v)})' if v else '    -      '
  p = f'{perm_p(r, t):.2f}' if len(r) > 1 and len(t) > 1 else '-'
  d = f'{np.mean(t) - np.mean(r):+5.0f}' if r and t else '-'
  print(f'{name:18s} {f(r):>11s} {f(t):>11s} {d:>6s} {p:>5s} {f(c):>11s}')
