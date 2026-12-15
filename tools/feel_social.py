"""How seeing the other robot changes the feelings readout (AFFECT_PLAN, social).

  python tools/feel_social.py ROLL.npz [ROLL2.npz ...] --out OUT.png

Per step and robot: is the other robot in the camera's view (within the 70 deg
field), fixated (within FIX deg of the gaze direction), and is the robot near
the charger (< NEAR m)? Mean P / A / D in each cell (other seen x near
charger), and P / A / D around the moments the other comes into view, split by
near / far from the charger.
"""
import argparse, importlib.util, math, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location('feelings', os.path.join(here, '..', 'embodied', 'core', 'feelings.py'))
feel = importlib.util.module_from_spec(spec); spec.loader.exec_module(feel)
HALF_FOV = math.radians(35)
COL = {'P': '#E69F00', 'A': '#0072B2', 'D': '#009E73'}
STY = {'P': ('-', 'o'), 'A': ('--', 's'), 'D': (':', '^')}


def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


def analyse(path, fix_deg, near_m):
  d = dict(np.load(path, allow_pickle=True))
  hz = float(d['hz']); T, n = d['x'].shape
  HALF_FOV = math.radians(float(d.get('cam_fov', 70.0)) / 2)
  ser = feel.series(d, n, hz)
  F = {k: np.array([[r[k] for r in ser[j]] for j in range(n)]).T for k in 'PAD'}
  vt = d['view_t']; gz = d['gaze']
  idx = np.clip(np.searchsorted(vt, np.arange(T), side='right') - 1, 0, len(vt) - 1)
  out = []
  for k in range(n):
    o = 1 - k
    dx, dy = d['x'][:, o] - d['x'][:, k], d['y'][:, o] - d['y'][:, k]
    bearing = np.arctan2(-dx, dy)            # heading convention: fwd = (-sin, cos)
    rel = wrap(bearing - d['yaw'][:, k])     # left positive
    gx = gz[idx, k, 0]
    gaze_ang = -np.arctan(gx * math.tan(HALF_FOV))
    inview = np.abs(rel) < HALF_FOV
    fix = inview & (np.abs(wrap(rel - gaze_ang)) < math.radians(fix_deg))
    near = d['dist_charger'][:, k] < near_m
    out.append(dict(P=F['P'][:, k], A=F['A'][:, k], D=F['D'][:, k], inview=inview,
                    fix=fix, near=near, dist=np.hypot(dx, dy), hz=hz))
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('rolls', nargs='+'); p.add_argument('--out', required=True)
  p.add_argument('--fix_deg', type=float, default=8.0)
  p.add_argument('--near', type=float, default=0.35)
  p.add_argument('--title', default='')
  a = p.parse_args()
  R = [r for f in a.rolls for r in analyse(f, a.fix_deg, a.near)]
  cat = lambda k: np.concatenate([r[k] for r in R])
  P, A, D = cat('P'), cat('A'), cat('D')
  iv, fx, nr = cat('inview'), cat('fix'), cat('near')
  rows = []
  for nm, m_near in (('far from charger', ~nr), ('near charger', nr)):
    for sn, m_s in (('other not in view', ~iv), ('other in view', iv & ~fx), ('other fixated', fx)):
      m = m_near & m_s
      rows.append((nm, sn, m.mean(), P[m].mean(), A[m].mean(), D[m].mean(),
                   P[m].std() / max(1, np.sqrt(m.sum() / 65)), A[m].std() / max(1, np.sqrt(m.sum() / 65)),
                   D[m].std() / max(1, np.sqrt(m.sum() / 65))))
  for r in rows:
    print(f'{r[0]:17s} {r[1]:18s} frac={r[2]:.3f}  P={r[3]:+.2f} A={r[4]:+.2f} D={r[5]:+.2f}')
  fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
  ax = axs[0]
  xs = np.arange(3); w = 0.13
  for i, key in enumerate('PAD'):
    for j, (nm, hatch) in enumerate((('far from charger', ''), ('near charger', '//'))):
      vals = [r[3 + i] for r in rows if r[0] == nm]
      errs = [r[6 + i] for r in rows if r[0] == nm]
      ax.bar(xs + (i * 2 + j - 2.5) * w, vals, w, yerr=errs, color=COL[key], hatch=hatch,
             edgecolor='white' if not hatch else '#333', label=f'{key}, {nm}')
  ax.set_xticks(xs); ax.set_xticklabels(['other not\nin view', 'other in view', 'other fixated'])
  ax.axhline(0, color='#999', lw=.7); ax.set_ylabel('mean P / A / D')
  ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.18))
  ax.set_title('feelings by what the robot sees', fontsize=12)
  w2 = int(3 * R[0]['hz']); lag = np.arange(-w2, w2 + 1) / R[0]['hz']
  for c, (nm, want) in enumerate((('far from charger', False), ('near charger', True))):
    ax = axs[1 + c]; ev = []
    for r in R:
      on = np.flatnonzero(np.diff(r['inview'].astype(int), prepend=0) == 1)
      ev += [(r, i) for i in on if w2 <= i < len(r['P']) - w2 and r['near'][i] == want]
    for key in 'PAD':
      if ev:
        M = np.stack([r[key][i - w2:i + w2 + 1] for r, i in ev])
        ax.plot(lag, M.mean(0), color=COL[key], ls=STY[key][0], marker=STY[key][1], markevery=40, lw=1.8, label=key)
    ax.axvline(0, color='#888', lw=.8); ax.set_ylim(-0.8, 0.8); ax.axhline(0, color='#ccc', lw=.6)
    ax.set_title(f'other comes into view, {nm} (n={len(ev)})', fontsize=11); ax.set_xlabel('s from event')
    if c == 0: ax.legend(frameon=False, fontsize=9)
  for ax in axs:
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(color='#e5e5e5', lw=.6, axis='y')
  fig.suptitle(a.title or 'Seeing the other robot and the feelings readout', fontsize=13)
  fig.tight_layout(); fig.savefig(a.out, dpi=125, facecolor='white'); print('wrote', a.out)


if __name__ == '__main__':
  main()
