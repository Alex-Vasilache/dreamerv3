"""Feelings readout around events in an arena rollout (AFFECT_PLAN step 3).

  python tools/feel_events.py ROLL.npz OUT.png [--title ...]
Top: per robot, energy (charging shaded), P/A/D over time, hits and meetings.
Bottom: event-triggered mean P, A, D around charge starts, hits, and meeting
the other robot (closer than 0.3 m), +-3 s.
"""
import argparse, importlib.util, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location(
    'feelings', os.path.join(os.path.dirname(__file__), '..', 'embodied', 'core', 'feelings.py'))
feel = importlib.util.module_from_spec(spec); spec.loader.exec_module(feel)

COL = {'P': '#E69F00', 'A': '#0072B2', 'D': '#009E73'}
STY = {'P': ('-', 'o'), 'A': ('--', 's'), 'D': (':', '^')}

def onsets(mask):
  m = mask.astype(int)
  return np.flatnonzero(np.diff(m, prepend=0) == 1)

def main():
  p = argparse.ArgumentParser()
  p.add_argument('roll'); p.add_argument('out'); p.add_argument('--title', default='')
  a = p.parse_args()
  d = dict(np.load(a.roll, allow_pickle=True))
  hz = float(d['hz']); n = d['energy'].shape[1]; T = d['energy'].shape[0]
  ser = feel.series(d, n, hz)
  F = {k: np.array([[r[k] for r in ser[j]] for j in range(n)]).T for k in 'PAD'}
  t = np.arange(T) / hz
  fig = plt.figure(figsize=(14, 4.2 * n + 4))
  gs = fig.add_gridspec(n * 2 + 1, 3, height_ratios=[1, 1.3] * n + [1.6])
  events = {}
  for k in range(n):
    ax = fig.add_subplot(gs[2 * k, :])
    ax.plot(t, d['energy'][:, k], color='#333', lw=1.5)
    ch = d['charging'][:, k] > 0
    ax.fill_between(t, 0, 1, where=ch, color='#D55E00', alpha=0.25, lw=0, label='charging')
    hits = onsets(d['impact'][:, k] > 1.0)
    meet = onsets(d['dist_other'][:, k] < 0.3)
    ax.vlines(t[hits], 0, 1, color='#CC79A7', lw=1, ls='--', label='hit')
    ax.vlines(t[meet], 0, 1, color='#56B4E9', lw=1, ls=':', label='meets other')
    ax.set_ylim(0, 1.02); ax.set_xlim(0, t[-1]); ax.set_ylabel(f'robot {k+1}\nenergy')
    if k == 0: ax.legend(loc='lower right', ncol=3, frameon=False, fontsize=9)
    ax2 = fig.add_subplot(gs[2 * k + 1, :], sharex=ax)
    for key in 'PAD':
      ax2.plot(t, F[key][:, k], color=COL[key], ls=STY[key][0], lw=1.3, label=key)
    ax2.set_ylim(-1.05, 1.05); ax2.set_ylabel('P / A / D'); ax2.axhline(0, color='#bbb', lw=.6)
    if k == 0: ax2.legend(loc='lower right', ncol=3, frameon=False, fontsize=9)
    ax2.set_xlabel('time (s)')
    for name, idx in (('charge starts', onsets(ch)), ('hits', hits), ('meets other', meet)):
      events.setdefault(name, []).extend((k, i) for i in idx)
  w = int(3 * hz); lag = np.arange(-w, w + 1) / hz
  for c, (name, ev) in enumerate(events.items()):
    ax = fig.add_subplot(gs[-1, c])
    ev = [(k, i) for k, i in ev if w <= i < T - w]
    for key in 'PAD':
      if not ev: continue
      M = np.stack([F[key][i - w:i + w + 1, k] for k, i in ev])
      ax.plot(lag, M.mean(0), color=COL[key], ls=STY[key][0], marker=STY[key][1], markevery=40, lw=1.8, label=key)
    ax.axvline(0, color='#888', lw=.8); ax.set_ylim(-1, 1)
    ax.set_title(f'around {name} (n={len(ev)})', fontsize=11); ax.set_xlabel('s from event')
    if c == 0: ax.set_ylabel('mean P / A / D'); ax.legend(frameon=False, fontsize=9)
  for ax in fig.axes:
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(color='#e3e3e3', lw=.6)
  fig.suptitle(a.title or str(d['run']), fontsize=13)
  fig.tight_layout(); fig.savefig(a.out, dpi=120, facecolor='white'); print('wrote', a.out)

if __name__ == '__main__':
  main()
