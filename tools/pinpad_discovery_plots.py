"""Figures for the pin pad six discovery-vs-keeping analysis (EXPERIMENTS 12-07).

Reads the per-run table written by tools/pinpad_discovery.py and the hold length
(epstats/log/hold_switch/avg) of variable-length-goal runs.
  /work/DoyaU/vasilache/work/plotenv/bin/python tools/pinpad_discovery_plots.py <pp6.pkl>
"""
import glob, json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'collapse_study'))
import figs

rows = pickle.load(open(sys.argv[1], 'rb'))
R = ['/bucket/DoyaU/vasilache/bucket/results/dreamerv3', '/work/DoyaU/vasilache/work']
OI = dict(black='#000000', sky='#56B4E9', blue='#0072B2', orange='#E69F00', purple='#CC79A7', green='#009E73', verm='#D55E00')


def family(c):
  if c.startswith('dreamerv3'):
    return 'dv3'
  if 'replay_mgrtd' in c:
    return 'both' if 'mgr_h800' in c else 'td'
  if 'mgr_h800' in c:
    return 'h800'
  if 'goal_hold' in c:
    return 'var'
  return 'fix'


FAM = [('fix', 'HRL fixed 8-step goals\n(mgr horizon ~800)', OI['blue'], 'o'),
       ('var', 'HRL variable goals\n(mgr horizon ~100)', OI['orange'], 's'),
       ('h800', 'HRL variable goals\n(mgr horizon 800)', OI['purple'], 'D'),
       ('td', 'HRL variable goals\n+ TD replay priority', OI['verm'], 'P'),
       ('both', 'HRL variable goals\n+ TD priority + horizon 800', OI['sky'], 'X'),
       ('dv3', 'flat\nDreamerV3', OI['black'], '^')]


def deut_check(cols):
  M = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])
  def lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
  def oklab(c):
    l = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]]) @ c)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ l
  L = [oklab(np.clip(M @ lin(c), 0, 1)) for c in cols]
  return min(np.linalg.norm(L[i] - L[j]) * 100 for i in range(len(L)) for j in range(i + 1, len(L)))


SHORT = {'fix': 'HRL fixed\n8-step goals\nhorizon ~800', 'var': 'HRL variable\ngoals\nhorizon ~100',
         'h800': 'HRL variable\ngoals\nhorizon 800', 'td': 'HRL variable\ngoals\n+ TD priority',
         'both': 'TD priority\n+ horizon\n800', 'dv3': 'flat\nDreamerV3'}
print('deuteranopia min pair distance: %.1f' % deut_check([f[2] for f in FAM]))


def hold_len(run):
  for r in R:
    for d in glob.glob(f'{r}/{run}_pinpad_six_*'):
      f = f'{d}/logdir/metrics.jsonl'
      if not os.path.exists(f):
        continue
      v = []
      for l in open(f):
        if 'hold_switch/avg' not in l:
          continue
        try:
          x = json.loads(l)
        except ValueError:
          continue
        if x['step'] <= 2e6 and x.get('epstats/log/hold_switch/avg'):
          v.append(x['epstats/log/hold_switch/avg'])
      return 1 / np.mean(v) if v else None
  return None


for r in rows:
  r['fam'] = family(r['cfg'])
  r['cls'] = 'never' if r['nhit'] == 0 else ('solved' if r['cross'] is not None else
                                             ('late' if r['first'] > 3.5e6 else 'lost'))
  r['hold'] = hold_len(r['run']) if r['fam'] in ('var', 'h800', 'td', 'both') else None
pickle.dump(rows, open(sys.argv[1], 'wb'))

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 17, 'axes.labelsize': 15, 'xtick.labelsize': 13,
                     'ytick.labelsize': 13, 'legend.fontsize': 14, 'axes.edgecolor': '#444444'})
fig, ax = plt.subplots(2, 3, figsize=(22, 11.5))
for a in ax.flat:
  a.grid(color='#d5d5d2', lw=0.7); a.set_axisbelow(True)

# (a) outcome shares per family
a = ax[0, 0]
CLS = [('never', 'never found', '#bbbbbb', ''), ('lost', 'found, then lost', OI['verm'], '//'),
       ('late', 'found after 3.5M', OI['green'], '..'), ('solved', 'solved', OI['blue'], '')]
x = np.arange(len(FAM))
bottom = np.zeros(len(FAM))
for key, lab, c, h in CLS:
  v = np.array([np.mean([r['cls'] == key for r in rows if r['fam'] == f[0]]) for f in FAM])
  a.bar(x, v, bottom=bottom, color=c, hatch=h, edgecolor='white', label=lab, width=0.7)
  for i, (vi, bi) in enumerate(zip(v, bottom)):
    if vi > 0.06:
      a.text(i, bi + vi / 2, f'{vi:.0%}', ha='center', va='center', fontsize=12)
  bottom += v
a.set_xticks(x); a.set_xticklabels([f'{SHORT[f[0]]}\nn={sum(r["fam"] == f[0] for r in rows)}' for f in FAM], fontsize=9.5)
a.set_ylim(0, 1); a.set_ylabel('share of runs')
a.set_title('(a) Outcome by 4M steps')
a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=12)

# (b) cumulative discovery with 95% Wilson band
a = ax[0, 1]
t = np.linspace(0, 4, 81)
for key, lab, c, m in FAM:
  fr = [r['first'] / 1e6 if r['first'] is not None else 99 for r in rows if r['fam'] == key]
  n = len(fr); p = np.array([np.mean(np.array(fr) <= ti) for ti in t])
  z = 1.96; den = 1 + z * z / n; cen = (p + z * z / (2 * n)) / den
  hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
  a.plot(t, p, color=c, lw=2.4, marker=m, markevery=10, label=f'{lab.replace(chr(10), " ")}, n={n}')
  a.fill_between(t, cen - hw, cen + hw, color=c, alpha=0.12)
a.set_xlabel('env steps (M)'); a.set_ylabel('share of runs with a first reward')
a.set_title('(b) When the sequence is first found'); a.set_ylim(0, 1); a.set_xlim(0, 4)
a.legend(loc='upper left', frameon=False, fontsize=10.5, handlelength=3.5)

# (c) every run that found it: first find vs rewarded episodes
a = ax[0, 2]
for key, lab, c, h in CLS[1:]:
  rs = [r for r in rows if r['cls'] == key]
  a.scatter([r['first'] / 1e6 for r in rs], [r['nhit'] for r in rs], s=55, color=c,
            marker={'lost': 'X', 'late': 'v', 'solved': 'o'}[key], edgecolor='white', lw=0.5, label=lab, zorder=3)
a.set_yscale('log'); a.set_xlim(0, 4)
a.set_xlabel('first rewarded episode (M env steps)'); a.set_ylabel('rewarded episodes by 4M')
a.set_title('(c) After the first find'); a.legend(loc='lower left', frameon=False, fontsize=12)

# (d) time from first find to solved
a = ax[1, 0]
d = [r['cross'] - r['first'] / 1e6 for r in rows if r['cls'] == 'solved']
a.hist(d, bins=np.arange(0, 3.01, 0.2), color=OI['blue'], edgecolor='white')
a.axvline(np.median(d), color='black', ls='--', lw=2, label=f'median {np.median(d):.2f}M')
a.set_xlabel('first find to sustained score 50 (M env steps)'); a.set_ylabel('solved runs')
a.set_title('(d) Keeping it, once found'); a.legend(frameon=False)

# (e) hold length vs discovery, variable-goal runs
a = ax[1, 1]
rs = [r for r in rows if r['hold'] is not None]
rng = np.random.default_rng(0)
for found, lab, c, m in [(False, 'never found', '#888888', 'o'), (True, 'found', OI['orange'], 's')]:
  v = [r['hold'] for r in rs if (r['nhit'] > 0) == found]
  a.scatter(v, (1 if found else 0) + rng.uniform(-0.15, 0.15, len(v)), s=40, color=c, marker=m,
            edgecolor='white', lw=0.4, label=f'{lab} (n={len(v)}, median {np.median(v):.1f})')
a.set_yticks([0, 1]); a.set_yticklabels(['never\nfound', 'found'])
a.set_xlabel('mean env steps per goal (first 2M)'); a.set_title('(e) Goal length, variable-goal runs')
a.legend(loc='center', frameon=False, fontsize=11)

# (f) share ever found by 4M, per family, 95% CI
a = ax[1, 2]
for i, (key, lab, c, m) in enumerate(FAM):
  v = [r['nhit'] > 0 for r in rows if r['fam'] == key]; n = len(v); p = np.mean(v)
  z = 1.96; den = 1 + z * z / n; cen = (p + z * z / (2 * n)) / den
  hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
  a.errorbar(i, p, yerr=[[p - (cen - hw)], [cen + hw - p]], fmt=m, color=c, ms=11, capsize=6, lw=2.4)
  a.text(i + 0.12, p, f'{sum(v)}/{n}', va='center', fontsize=12)
a.set_xticks(range(len(FAM))); a.set_xticklabels([SHORT[f[0]] for f in FAM], fontsize=9.5); a.set_xlim(-0.5, len(FAM) - 0.3)
a.set_ylim(0, 1); a.set_ylabel('share ever found by 4M')
a.set_title('(f) Discovery rate, 95% CI')

fig.tight_layout(h_pad=2.5)
out = figs.figdir('pp6disc_overview')
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}/pp6disc_overview.{ext}', dpi=200, facecolor='white')
print(out + '/pp6disc_overview.png')
