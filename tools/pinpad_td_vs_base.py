"""Pin pad six: our recipe with and without TD replay priority (replay_mgrtd), h1138-h1192.

Reads the per-run table from tools/pinpad_discovery.py (finished runs only, cut at 4M)
and the episode returns from scores.jsonl.
  /work/DoyaU/vasilache/work/plotenv/bin/python tools/pinpad_td_vs_base.py <pp6.pkl>
"""
import glob, json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'collapse_study'))
import figs

R = ['/bucket/DoyaU/vasilache/bucket/results/dreamerv3', '/work/DoyaU/vasilache/work']
B = ('director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-'
     'goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch')
ARMS = [('base', B, 'our agent', '#0072B2', 'o'),
        ('td', B + '-replay_mgrtd', 'our agent + TD replay priority', '#D55E00', 's')]
rows = pickle.load(open(sys.argv[1], 'rb'))
for r in rows:
  r['cls'] = 'never' if r['nhit'] == 0 else ('solved' if r['cross'] is not None else
                                             ('late' if r['first'] > 3.5e6 else 'lost'))


def curve(run):
  for root in R:
    for d in glob.glob(f'{root}/{run}_pinpad_six_*'):
      a = []
      for l in open(f'{d}/logdir/scores.jsonl'):
        if 'episode/score' not in l:
          continue
        try:
          x = json.loads(l)
        except ValueError:
          continue
        a.append((x['step'], x['episode/score']))
      a = np.array(a); a = a[a[:, 0] < 4e6]
      b = (a[:, 0] // 2e5).astype(int)
      return np.array([a[b == i, 1].mean() if (b == i).any() else np.nan for i in range(20)])


plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15, 'xtick.labelsize': 13,
                     'ytick.labelsize': 13, 'legend.fontsize': 14, 'axes.edgecolor': '#444444'})
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
for a in ax.flat:
  a.grid(color='#d5d5d2', lw=0.7); a.set_axisbelow(True)
sel = {k: sorted([r for r in rows if r['cfg'] == cfg], key=lambda r: int(r['seed'])) for k, cfg, *_ in ARMS}

# (a) share of seeds with a first reward over time
a = ax[0, 0]
t = np.linspace(0, 4, 201)
for k, _, lab, c, m in ARMS:
  fr = np.array([r['first'] / 1e6 if r['first'] is not None else 99 for r in sel[k]])
  a.step(t, [np.mean(fr <= x) for x in t], where='post', color=c, lw=3, label=f'{lab} (n={len(fr)})')
a.set_xlim(0, 4); a.set_ylim(0, 1)
a.set_xlabel('env steps (M)'); a.set_ylabel('share of seeds with a first reward')
a.set_title('(a) Finding the reward'); a.legend(loc='upper left', frameon=False)

# (b) one row per seed: when it was first found and how it ended
a = ax[0, 1]
OUT = {'solved': ('solved', 'o', 1.0), 'lost': ('found, not kept', 'X', 1.0), 'late': ('found after 3.5M', 'v', 1.0)}
y = 0; ticks = []
for k, _, lab, c, m in ARMS:
  a.text(0.03, y - 0.9, 'our agent' if k == 'base' else 'our agent + TD priority', color=c, ha='left', va='center', fontsize=14, weight='bold')
  y += 0.4
  for r in sel[k]:
    a.plot([0, 4], [y, y], color='#e4e4e0', lw=1, zorder=1)
    if r['first'] is not None:
      a.scatter(r['first'] / 1e6, y, s=140, color=c, marker=OUT[r['cls']][1], edgecolor='white', lw=0.6, zorder=3)
    ticks.append((y, f's{r["seed"]}'))
    y += 1
  y += 1.2
a.set_yticks([p for p, _ in ticks]); a.set_yticklabels([s for _, s in ticks], fontsize=11)
a.set_xlim(0, 4); a.set_xlabel('first rewarded episode (M env steps)', labelpad=2)
a.set_title('(b) Each seed (no marker: never found)')
for key, (lab, mk, _) in OUT.items():
  if not any(r['cls'] == key for v in sel.values() for r in v): continue
  a.scatter([], [], marker=mk, s=110, color='#666666', label=lab)
a.set_ylim(y - 0.6, -1.6)
a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=13)

# (c) episode return
a = ax[1, 0]
x = (np.arange(20) + 0.5) * 0.2
for k, _, lab, c, m in ARMS:
  cs = np.array([curve(r['run']) for r in sel[k]])
  for cc in cs:
    a.plot(x, cc, color=c, lw=0.8, alpha=0.35)
  a.plot(x, np.nanmean(cs, 0), color=c, lw=3.2, marker=m, markevery=2, ms=8, label=f'{lab}, mean')
a.set_xlim(0, 4); a.set_ylim(bottom=0)
a.set_xlabel('env steps (M)'); a.set_ylabel('episode return')
a.set_title('(c) Return (thin: single seeds)'); a.legend(loc='upper left', frameon=False)

# (d) outcome counts
a = ax[1, 1]
CLS = [('never', 'never found', '#bbbbbb', ''), ('lost', 'found, not kept', '#E69F00', '//'),
       ('late', 'found after 3.5M', '#56B4E9', '..'), ('solved', 'solved (score 50 kept)', '#009E73', '')]
bottom = np.zeros(2)
for key, lab, c, h in CLS:
  v = np.array([sum(r['cls'] == key for r in sel[k]) for k, *_ in ARMS])
  if not v.any(): continue
  a.bar([0, 1], v, bottom=bottom, color=c, hatch=h, edgecolor='white', width=0.6, label=lab)
  for i in range(2):
    if v[i]:
      a.text(i, bottom[i] + v[i] / 2, str(v[i]), ha='center', va='center', fontsize=15)
  bottom += v
a.set_xticks([0, 1]); a.set_xticklabels(['our agent', 'with TD\npriority'])
a.set_ylabel('seeds'); a.set_xlim(-0.6, 2.4)
a.set_title('(d) Outcome by 4M steps'); a.legend(loc='upper right', frameon=False, fontsize=12)

fig.tight_layout(h_pad=2.0)
out = figs.figdir('pp6disc_td')
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}/pp6disc_td.{ext}', dpi=200, facecolor='white')
print(out + '/pp6disc_td.png')
