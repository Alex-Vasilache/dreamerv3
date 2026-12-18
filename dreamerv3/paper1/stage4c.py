"""Stage 4 with the spread trained on recordings the guess never saw.

Stage 4 fitted sigma on the jump's residuals on the jump's OWN training data,
where they are too small, so sigma was too small on new episodes (all three
games, worse with length). Here the stage-3 jump is untouched and sigma is
trained on older replay chunks, outside the newest --chunks it was trained on.
The number of steps (3k, 10k or 30k) is chosen by likelihood on the chunks
stage 3 held out, never on test episodes. Pass mark: unchanged from stage 4.

  python -m dreamerv3.paper1.stage4c --env E --run RUN --model DIR --out DIR
"""

import argparse
import json
import os
import pathlib
import pickle
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from dreamerv3.paper1 import stage2, stage4  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--model', required=True, help='stage-3 output directory')
  p.add_argument('--out', required=True)
  p.add_argument('--chunks', type=int, default=1000, help='as in stage 3')
  p.add_argument('--extra', type=int, default=1500, help='max unseen chunks')
  p.add_argument('--unseen', default='',
                 help='held-out chunks from split.py instead of older replay')
  p.add_argument('--guess', default='',
                 help='stage4b .pkl: take the jointly trained guess from it')
  p.add_argument('--kind', default='macro', help='macro or raw (exact actions)')
  p.add_argument('--steps', default='3000,10000,30000')
  p.add_argument('--n', type=int, default=2048)
  p.add_argument('--seed', type=int, default=0)
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run)
  ld = lambda f: {k: v for k, v in np.load(f).items()}
  tr = ld(f'{a.model}/train_{a.env}_c{a.chunks}.npz')
  te = ld(f'{a.model}/test_{a.env}_32x1500.npz')
  N = len(tr['first'])
  if a.unseen:
    new = ld(a.unseen)
  else:
    full = [f for f in os.listdir(stage2.replay_dir(a.run))
            if f.endswith('-1024.npz')]
    total = min(len(full), a.chunks + a.extra) // 8 * 8
    new = stage2.replay_states(wm, a.run, total)
    # the newest chunks must be exactly stage 3's training set, the rest unseen
    assert np.array_equal(new['action'][-N:], tr['action'])
    new = {k: v[:-N] for k, v in new.items()}
  va = {k: v[:max(1, N // 20)] for k, v in tr.items()}  # stage 3's held-out
  del tr
  print('unseen chunks', len(new['first']), 'selection', len(va['first']))
  for d in (new, te, va):
    d['avec'] = stage2.action_vec(a.env, d['action'])
  with open(f'{a.model}/stage2_{a.env}_{a.kind}_s{a.seed}.pkl', 'rb') as f:
    ck = pickle.load(f)
  if a.guess:
    with open(a.guess, 'rb') as f:
      ck['params'] = pickle.load(f)['mean']
  sd = np.asarray(ck['sd'], np.float32)
  stage2.M = int(ck.get('M', 8))  # macro size the guess was trained with
  res = dict(env=a.env, args=vars(a), unseen=len(new['first']), tried={})
  best = None
  for steps in map(int, a.steps.split(',')):
    J = stage4.SigmaJump(
        ck['params'], a.kind, new['deter'].shape[-1], new['stoch'].shape[-1],
        int(te['classes']), new['avec'].shape[-1], ck['mean'], sd, seed=a.seed)
    hist = J.fit(new, steps, seed=a.seed)
    sel, _ = stage4.calibration(J, va, va, sd, a.n)
    nll = float(np.mean([r['raw']['nll'] for r in sel.values()]))
    res['tried'][steps] = dict(select_nll=nll, hist=hist)
    print(f'== {a.env} steps {steps} selection nll {nll:.4f}', flush=True)
    if best is None or nll < best[0]:
      best = nll, steps, J
  _, res['steps'], J = best
  name = f'{a.out}/stage4c_{a.env}_s{a.seed}' + (
      '' if a.kind == 'macro' else '_' + a.kind)
  with open(name + '.pkl', 'wb') as f:
    pickle.dump(J.jax.tree.map(np.asarray, J.params['sig']), f)
  res['L'], curves = stage4.calibration(J, te, va, sd, a.n)
  np.savez_compressed(name + '_curves.npz', **curves)
  with open(name + '.json', 'w') as f:
    json.dump(res, f, indent=1)
  print('PASS' if all(r['pass'] for r in res['L'].values()) else 'FAIL',
        {L: r['pass'] for L, r in res['L'].items()}, flush=True)
  res['image'], tiles = stage4.images(a.env, wm, J, sd)
  np.savez_compressed(name + '_images.npz', **tiles)
  with open(name + '.json', 'w') as f:
    json.dump(res, f, indent=1)
  print('DONE')


if __name__ == '__main__':
  main()
