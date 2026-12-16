"""Plot stage 1 (macro codec in the real environments). Python 3.6 compatible.

  /work/DoyaU/vasilache/work/plotenv/bin/python stage1_plot.py DIR
reads DIR/stage1_<env>.npz and writes per-env galleries and a summary figure.
"""

import glob
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GREEN, BLACK = '#00a86b', '#0b0d0c'
COLS = {'pinpad': '#00a86b', 'cartpole': '#c2185b', 'antmaze': '#0072b2',
        'breakout': '#e69f00', 'crafter': '#56b4e9'}
TITLE = {'pinpad': 'Pin pad four: agent path', 'cartpole':
         'Cartpole: pole angle over time', 'antmaze': 'Ant Maze M: torso path (x, y)',
         'breakout': 'Breakout: paddle x over time', 'crafter':
         'Crafter: player path on the map'}


def background(ax, d, si, start_xy=None):
  d = {k: (v[si] if k.startswith('bg_') else v) for k, v in d.items()}
  if 'bg_img' in d:
    ax.imshow(d['bg_img'], extent=tuple(d['bg_extent']), interpolation='nearest')
  if 'bg_walls' in d:
    for x, y, s in d['bg_walls']:
      ax.add_patch(mp.Rectangle((x - s / 2, y - s / 2), s, s, color='#4d5652', lw=0))
  if 'bg_crop' in d and start_xy is not None:
    r = float(d['bg_crop'][0])
    ax.set_xlim(start_xy[0] - r, start_xy[0] + r)
    if 'bg_img' in d:  # image rows grow downward
      ax.set_ylim(start_xy[1] + r, start_xy[1] - r)
    else:
      ax.set_ylim(start_xy[1] - r, start_xy[1] + r)


def breaks(q, name):
  """Insert NaN where a grid-world path jumps more than one cell (reset)."""
  if name not in ('crafter', 'pinpad') or len(q) < 2:
    return q
  jump = np.abs(np.diff(q, axis=0)).sum(-1) > 1.5
  out = [q[0]]
  for i in range(1, len(q)):
    if jump[i - 1]:
      out.append(np.full(q.shape[1], np.nan))
    out.append(q[i])
  return np.array(out)


def gallery(d, out, start):
  name = str(d['name'])
  lengths = list(d['lengths'])
  fig, axes = plt.subplots(1, len(lengths), figsize=(3.1 * len(lengths), 3.5))
  for ax, L in zip(axes, lengths):
    idx = np.where((d['start'] == start) & (d['L'] == L))[0][0]
    real, paths = d['real'][idx], d['paths'][idx]
    k, lo, hi = d['bin'][idx]
    if name in ('breakout', 'cartpole'):
      dim, f = (0, 1.0) if name == 'breakout' else (1, 180 / np.pi)
      for p in paths:
        ax.plot(f * p[:, dim], color=GREEN, alpha=.35, lw=1)
      ax.plot(f * real[:, dim], color=BLACK, lw=2)
      ax.set_xlabel('step')
      if name == 'breakout':
        ax.set_ylim(0, 144)
        ax.set_ylabel('paddle x (pixels)')
      else:
        ax.set_ylabel('pole angle (deg, 0 = up)')
    else:
      background(ax, d, start, real[0])
      for p in paths:
        ok = ~np.isnan(p[:, 0])
        q = p[ok]
        qb = breaks(q, name)
        ax.plot(qb[:, 0], qb[:, 1], color=GREEN, alpha=.35, lw=1)
        ax.plot(q[-1, 0], q[-1, 1], 'o', color=GREEN, ms=3.5, alpha=.8)
      ok = ~np.isnan(real[:, 0])
      r = real[ok]
      rb = breaks(r, name)
      ax.plot(rb[:, 0], rb[:, 1], color=BLACK, lw=2)
      ax.plot(r[-1, 0], r[-1, 1], 'o', color=BLACK, ms=6)
      ax.plot(r[0, 0], r[0, 1], 'o', mfc='white', mec=BLACK, ms=7)
      if name == 'antmaze':
        ax.set_aspect('equal')
    ax.set_title('Δ = %d' % L + ('' if lo == hi else '  (bin %d–%d)' % (lo, hi)),
                 fontsize=12)
    ax.tick_params(labelsize=8)
  fig.suptitle('%s. Black: real actions; green: %d decodings of their macro (M = %d). Actions: %s'
               % (TITLE[name], d['paths'].shape[1], int(d['M']), str(d['source'])),
               fontsize=11)
  fig.tight_layout(rect=(0, 0, 1, 0.93))
  for ext in ('png', 'pdf'):
    fig.savefig('%s/stage1_%s_gallery_s%d.%s' % (out, name, start, ext), dpi=150,
                facecolor='white')
  plt.close(fig)


def summary(ds, out):
  fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
  table = {}
  for d in ds:
    name = str(d['name'])
    Ls, rel, agr = [], [], []
    for L in d['lengths']:
      m = d['L'] == L
      err = d['err'][m].mean()
      disp = max(d['disp'][m].mean(), 1e-6)
      Ls.append(int(L))
      rel.append(float(err / disp))
      agr.append(float(d['agree'][m].mean()))
    table[name] = {'L': Ls, 'end_err_rel': rel, 'agree': agr,
                   'disp': [float(d['disp'][d['L'] == L].mean()) for L in d['lengths']]}
    ax[0].plot(Ls, rel, 'o-', color=COLS[name], label=name, lw=2)
    if bool(d['discrete']):
      ax[1].plot(Ls, agr, 'o-', color=COLS[name], label=name, lw=2)
    else:
      ax[1].plot(Ls, [1 + a for a in agr], 's--', color=COLS[name],
                 label=name + ' (1 − mean |Δa|)', lw=2)
  M = int(ds[0]['M'])
  for a in ax:
    a.set_xscale('log', basex=2)  # mpl 3.3 in plotenv
    a.axvline(M, color='#999', ls='--', lw=1)
    a.set_xlabel('macro length Δ (steps)')
    a.legend(fontsize=9)
  ax[0].set_ylabel('end-point error / real displacement')
  ax[0].set_title('Where decoded macros end up')
  ax[1].set_ylabel('share of steps that match the real action')
  ax[1].set_title('How closely decoded actions follow the real ones')
  ax[1].set_ylim(0, 1.05)
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig('%s/stage1_summary.%s' % (out, ext), dpi=150, facecolor='white')
  plt.close(fig)
  with open('%s/stage1_summary.json' % out, 'w') as f:
    json.dump(table, f, indent=1)
  return table


def main():
  out = sys.argv[1]
  ds = []
  for f in sorted(glob.glob(out + '/stage1_*.npz')):
    d = dict(np.load(f, allow_pickle=False))
    ds.append(d)
    for s in sorted(set(d['start'].tolist()))[:3]:
      gallery(d, out, s)
  t = summary(ds, out)
  print(json.dumps(t))


if __name__ == '__main__':
  main()
