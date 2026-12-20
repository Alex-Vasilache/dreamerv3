"""What one macro is sure about at each length: pictures for the paper.

As in H-JEPA, a decoder used only for display: the world model's decoder,
fine-tuned on (state, real frame) pairs where the state is
  - the real state at t+L (so known things stay sharp),
  - the jump's prediction from a lossless macro (M = 128: exact actions),
  - the jump's prediction from the macro used in the paper (M = 8),
for L in 1..128. One start, one macro, one jump, one picture: the h guess and
the full z probabilities, no sampling. With a squared pixel error the decoder's
best picture is the average frame given that state, so what the input leaves
open comes out blurred. Lossless vs M = 8 separates the blur that the macro's
lost detail adds from the blur of the world itself (and of the model).

Decoder data: fresh episodes of the trained policy, seed 3. Figure and numbers:
other fresh episodes, seed 2. Examples by a fixed rule (one start 10 steps into
an episode, two random starts, all with 128 steps left), not picked by eye.

  python -m dreamerv3.paper1.stage_fig --env E --run RUN --model DIR8 \
      --lossless DIR128 --out DIR
"""

import argparse
import json
import os
import pathlib
import pickle
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from dreamerv3.paper1 import stage2, stage2_images  # noqa: E402

FIG_L = (1, 8, 32, 64, 128)
CHAIN = (8, 16, 32, 64)  # one macro per link; totals 8, 24, 56, 120


def load_jump(path, d):
  with open(path, 'rb') as f:
    ck = pickle.load(f)
  stage2.M = int(ck.get('M', 8))
  J = stage2.Jump('macro', d['deter'].shape[-1], d['stoch'].shape[-1],
                  int(d['classes']), d['avec'].shape[-1], ck['mean'], ck['sd'])
  J.params = ck['params']
  J.M = stage2.M
  return J


def states(J, d, b, t, L):
  """-> h [N, D], z probabilities [N, S, C]. L = 0: the real state."""
  C = int(d['classes'])
  if J is None:
    return d['deter'][b, t + L].astype(np.float32), \
        np.eye(C, dtype=np.float32)[d['stoch'][b, t + L]]
  T = d['first'].shape[1]
  tt = np.minimum(t[:, None] + np.arange(J.maxL)[None], T - 1)
  acts = d['avec'][b[:, None], tt] * (np.arange(J.maxL) < L[:, None])[..., None]
  h, lg = J.predict(d['deter'][b, t], d['stoch'][b, t], acts,
                    np.asarray(L, np.int32))
  return h.astype(np.float32), stage2.softmax(lg).astype(np.float32)


def chain(J, d, b, t):
  """Macros of CHAIN lengths, each from the last jump's guess (z = argmax).
  -> list of (total, h, z probabilities); and the single jumps of each total."""
  h, z = d['deter'][b, t].astype(np.float32), d['stoch'][b, t]
  T, out, single, tot = d['first'].shape[1], [], [], 0
  for L in CHAIN:
    s = t + tot
    tt = np.minimum(s[:, None] + np.arange(J.maxL)[None], T - 1)
    acts = d['avec'][b[:, None], tt] * (np.arange(J.maxL) < L)[None, :, None]
    h, lg = J.predict(h, z, acts, np.full(len(b), L, np.int32))
    tot += L
    p = stage2.softmax(lg).astype(np.float32)
    out.append((tot, h.astype(np.float32), p))
    z = p.argmax(-1)
    single.append(states(J, d, b, t, np.full(len(b), tot)))
  return out, single


def pairs(models, d, key, n, rng):
  """n training pairs: random start, length and source (real / M128 / M8)."""
  room = stage2.room_of(d['first'])
  c = np.argwhere(room >= 1)
  c = c[rng.integers(len(c), size=n)]
  L = np.array(stage2.LENGTHS)[rng.integers(len(stage2.LENGTHS), size=n)]
  L = np.minimum(L, room[c[:, 0], c[:, 1]])
  src = rng.integers(len(models), size=n)
  H = np.zeros((n, d['deter'].shape[-1]), np.float16)
  Z = np.zeros((n, *d['stoch'].shape[-1:], int(d['classes'])), np.float16)
  for s, J in enumerate(models):
    i = np.nonzero(src == s)[0]
    for j in range(0, len(i), 4096):
      k = i[j:j + 4096]
      h, z = states(J, d, c[k, 0], c[k, 1], L[k])
      H[k], Z[k] = h, z
  X = d['image'][c[:, 0], c[:, 1] + L]
  return H, Z, X


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--model', required=True, help='dir with the M=8 guess')
  p.add_argument('--lossless', required=True, help='dir with the M=128 guess')
  p.add_argument('--out', required=True)
  p.add_argument('--B', type=int, default=32)
  p.add_argument('--T', type=int, default=1000)
  p.add_argument('--pairs', type=int, default=60000)
  p.add_argument('--steps', type=int, default=20000)
  p.add_argument('--batch', type=int, default=64)
  p.add_argument('--starts', type=int, default=512)
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run)
  t0 = time.time()
  tr, key = stage2_images.collect(wm, a.B, a.T, seed=3)
  te, _ = stage2_images.collect(wm, 16, 700, seed=2)
  print(f'episodes {time.time() - t0:.0f}s, image key {key}', flush=True)
  for d in (tr, te):
    d['avec'] = stage2.action_vec(a.env, d['action'])
  f = lambda D, M: f'{D}/stage2_{a.env}_macro_s0.pkl'
  J8, J128 = load_jump(f(a.model, 8), tr), load_jump(f(a.lossless, 128), tr)
  assert (J8.M, J128.M) == (8, 128), (J8.M, J128.M)
  models = [None, J128, J8]
  names = ['real', 'lossless', 'macro']
  rng = np.random.default_rng(0)
  H, Z, X = pairs(models, tr, key, a.pairs, rng)
  Hv, Zv, Xv = pairs(models, te, key, 2048, np.random.default_rng(1))
  u = lambda x: x.astype(np.float32) / 255

  def sample(i):
    k = rng.integers(len(H), size=a.batch)
    return H[k], Z[k], u(X[k])

  def val():
    return [(Hv[i:i + 256], Zv[i:i + 256], u(Xv[i:i + 256]))
            for i in range(0, len(Hv), 256)]

  # the examples (fixed rule) and the scoring starts, on the seed-2 episodes
  room = stage2.room_of(te['first'])
  age = np.zeros_like(room)
  for t in range(1, room.shape[1]):
    age[:, t] = np.where(te['first'][:, t], 0, age[:, t - 1] + 1)
  r2 = np.random.default_rng(2)
  early = np.argwhere((room >= 128) & (age == 10))
  anyt = np.argwhere(room >= 128)
  ex = np.concatenate([early[:1], anyt[r2.permutation(len(anyt))[:2]]])
  sc = anyt[r2.permutation(len(anyt))[:a.starts]]

  def score(tag):
    out, tiles = {}, {}
    for L in FIG_L:
      row = {}
      for J, nm in zip(models, names):
        b, t = np.concatenate([ex, sc]).T
        h, z = states(J, te, b, t, np.full(len(b), L))
        img = wm.decode(h, z)[key]
        Xr, X0 = u(te['image'][b, t + L]), u(te['image'][b, t])
        mov = np.abs(Xr - X0).max(-1) > 0.1
        e = ((img - Xr) ** 2).mean(-1)
        row[nm] = dict(all=float(e[len(ex):].mean()),
                       moving=float(e[len(ex):][mov[len(ex):]].mean()))
        tiles[f'{nm}_{L}'] = (np.clip(img[:len(ex)], 0, 1) * 255).astype(
            np.uint8)
        tiles[f'true_{L}'] = te['image'][b[:len(ex)], t[:len(ex)] + L]
      out[str(L)] = row
      print(tag, L, json.dumps(row), flush=True)
    tiles['start'] = te['image'][ex[:, 0], ex[:, 1]]
    return out, tiles

  res = dict(env=a.env, run=a.run, key=key, args=vars(a))
  res['before'], tiles0 = score('before')
  res['hist'] = wm.finetune_decoder(sample, key, a.steps, val=val)
  res['after'], tiles = score('after')
  # second figure: a chain of macros through one episode vs one long jump
  b, t = np.concatenate([ex, sc]).T
  links, single = chain(J8, te, b, t)
  res['chain'] = {}
  for (tot, h, z), (hs, zs) in zip(links, single):
    Xr = u(te['image'][b, t + tot])
    mov = np.abs(Xr - u(te['image'][b, t])).max(-1) > 0.1
    row = {}
    for nm, (hh, zz) in (('chain', (h, z)), ('single', (hs, zs))):
      img = wm.decode(hh, zz)[key]
      e = ((img - Xr) ** 2).mean(-1)[len(ex):]
      row[nm] = dict(all=float(e.mean()), moving=float(e[mov[len(ex):]].mean()))
      tiles[f'{nm}chain_{tot}'] = (np.clip(img[:len(ex)], 0, 1) * 255).astype(
          np.uint8)
    tiles[f'truechain_{tot}'] = te['image'][b[:len(ex)], t[:len(ex)] + tot]
    res['chain'][str(tot)] = row
    print('chain', tot, json.dumps(row), flush=True)
  np.savez_compressed(f'{a.out}/fig_{a.env}.npz', lengths=np.array(FIG_L),
                      **tiles, **{f'wmdec_{k}': v for k, v in tiles0.items()
                                  if k.startswith('macro')})
  with open(f'{a.out}/fig_{a.env}.json', 'w') as f:
    json.dump(res, f, indent=1)
  print('DONE')


if __name__ == '__main__':
  main()
