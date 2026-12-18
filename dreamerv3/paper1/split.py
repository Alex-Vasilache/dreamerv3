"""Random split of stage 2's training chunks: most for the guess, some for the
spread. stage4c took the spread's data from OLDER replay, which is a different
(worse) policy in Breakout and Pin pad; here both parts are the same mixture.

  python -m dreamerv3.paper1.split --env E --src STAGE2DIR --chunks N --out DIR
Writes DIR/train_E_c{n}.npz (read by stage2 --chunks n) and DIR/unseen_E.npz
(read by stage4c --unseen), and links the test episodes.
"""
import argparse
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

p = argparse.ArgumentParser()
p.add_argument('--env', required=True)
p.add_argument('--src', required=True)
p.add_argument('--out', required=True)
p.add_argument('--chunks', type=int, required=True)
p.add_argument('--frac', type=float, default=0.2)
p.add_argument('--run', default='', help='make the source file from this run if missing')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
src = f'{a.src}/train_{a.env}_c{a.chunks}.npz'
if not os.path.exists(src):
  from dreamerv3.paper1 import stage2
  from dreamerv3.paper1.wm import WM
  os.makedirs(a.src, exist_ok=True)
  stage2.cached(src, lambda: stage2.replay_states(WM(a.run), a.run, a.chunks))
with np.load(src) as z:
  d = {k: z[k] for k in z.files}
B = len(d['first'])
assert all(len(v) == B for v in d.values() if np.ndim(v)), 'chunk axis'
perm = np.random.default_rng(0).permutation(B)
m = int(round(B * a.frac))
for name, idx in ((f'unseen_{a.env}', perm[:m]),
                  (f'train_{a.env}_c{B - m}', perm[m:])):
  np.savez(f'{a.out}/{name}.npz',
           **{k: v[idx] if np.ndim(v) else v for k, v in d.items()})
  print(name, len(idx), flush=True)
test = f'test_{a.env}_32x1500.npz'
if os.path.exists(f'{a.src}/{test}') and not os.path.exists(f'{a.out}/{test}'):
  os.link(f'{a.src}/{test}', f'{a.out}/{test}')
print('DONE')
