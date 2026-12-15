"""Summaries of arena rollouts (tools/arena_rollout.py .npz files).

  python tools/arena_analysis.py OUT.json label=a.npz [label=b.npz ...]

Per rollout (robots r = 0..R-1, steps t):
  charges_per_min   charging episodes per robot-minute (rising edges of charging)
  energy_mean       mean energy
  deaths_per_min    lives ended (is_first after the start) per robot-minute
  upright_frac      share of steps with |tilt| < 3 deg (balanced, not on a bumper)
  near_other_frac   share of steps the robots are within 0.3 m of each other
  contested_frac    share of steps both robots are within 0.3 m of the same pad
  hungrier_wins     of the charging steps while both were within 0.5 m of the pad,
                    the share taken by the robot with lower energy
  both_on_pads_frac (joint charger) share of steps both robots sit on pads
  display_energy_r2 R^2 of energy from the robot's own display colour (linear,
                    5-fold cross-validated), and the same with display shuffled in
                    time (chance level)
  display_other_r2  R^2 of the OTHER robot's energy from this robot's display
"""

import json
import sys

import numpy as np


def cv_r2(x, y, folds=5, seed=0):
  n = len(y)
  if n < 50 or np.std(y) < 1e-6:
    return float('nan')
  idx = np.arange(n)
  blocks = np.array_split(idx, folds)   # contiguous blocks: no leakage in time
  pred = np.zeros(n)
  X = np.concatenate([x, np.ones((n, 1))], 1)
  for b in blocks:
    tr = np.setdiff1d(idx, b)
    w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
    pred[b] = X[b] @ w
  return float(1 - np.mean((y - pred) ** 2) / np.var(y))


def summarize(path):
  d = np.load(path)
  hz = float(d['hz'])
  E = d['energy']                     # (T, R)
  T, R = E.shape
  minutes = T / hz / 60
  out = {}
  ch = d['charging'] > 0
  rises = (ch[1:] & ~ch[:-1]).sum(0)
  out['charges_per_min'] = float(rises.sum() / (R * minutes))
  out['energy_mean'] = float(E.mean())
  out['deaths_per_min'] = float(d['first'][1:].sum() / (R * minutes))
  out['upright_frac'] = float((np.abs(np.degrees(d['theta'])) < 3).mean())
  if R >= 2:
    xy = np.stack([d['x'], d['y']], -1)          # (T, R, 2)
    pads = d['pad'].reshape(T, -1, 2)            # (T, P, 2)
    dist_rr = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=-1)
    out['near_other_frac'] = float((dist_rr < 0.3).mean())
    dpad = np.linalg.norm(xy[:, :, None] - pads[:, None], axis=-1)  # (T, R, P)
    near = dpad.min(-1)
    out['contested_frac'] = float(((dpad < 0.3).all(1)).any(-1).mean())
    both_close = (near < 0.5).all(1)
    charging_one = ch.sum(1) == 1
    sel = both_close & charging_one
    if sel.sum() > 10:
      winner = ch[sel].argmax(1)
      hungrier = E[sel].argmin(1)
      out['hungrier_wins'] = float((winner == hungrier).mean())
      out['hungrier_wins_n'] = int(sel.sum())
    if pads.shape[1] == 2:
      on = dpad.min(-1) < 0.15
      out['both_on_pads_frac'] = float(on.all(1).mean())
    disp = d['display']                          # (T, R, 3)
    if disp.std(0).max() > 1e-4:
      r2, r2s, r2o = [], [], []
      rng = np.random.default_rng(0)
      for r in range(R):
        r2.append(cv_r2(disp[:, r], E[:, r]))
        r2s.append(cv_r2(disp[rng.permutation(T), r], E[:, r]))
        r2o.append(cv_r2(disp[:, r], E[:, 1 - r]))
      out['display_energy_r2'] = float(np.nanmean(r2))
      out['display_energy_r2_shuffled'] = float(np.nanmean(r2s))
      out['display_other_r2'] = float(np.nanmean(r2o))
      out['display_std'] = float(disp.std(0).mean())
  return out


def main():
  out_path, items = sys.argv[1], sys.argv[2:]
  res = {}
  for item in items:
    label, path = item.split('=', 1)
    res.setdefault(label, []).append(summarize(path))
  agg = {}
  for label, rows in res.items():
    keys = sorted(set().union(*rows))
    agg[label] = {k: (float(np.nanmean([r.get(k, np.nan) for r in rows])),
                      float(np.nanstd([r.get(k, np.nan) for r in rows])),
                      len(rows)) for k in keys}
  json.dump(dict(runs=res, mean_std_n=agg), open(out_path, 'w'), indent=1)
  for label, s in agg.items():
    print(label, {k: f'{m:.3f}±{sd:.3f}' for k, (m, sd, n) in s.items()})


if __name__ == '__main__':
  main()
