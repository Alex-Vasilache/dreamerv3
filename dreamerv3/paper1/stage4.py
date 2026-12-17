"""Stage 4: one jump that also says how sure it is.

The stage-3 jump (macro input) stays frozen: same best guess, same errors. A
second network reads the same inputs plus that guess and gives a spread sigma
for every feature of h, trained by Gaussian likelihood on the jump's residual.
(For z the jump already gives probabilities; their honesty is reported too.)

PASS MARK, fixed before the first run, on fresh test episodes, for every
length, averaged over features and starts, with no recalibration:
  coverage  share of errors inside 1 sigma in [0.63, 0.73]   (honest: 0.68)
  ratio     mean of (error / sigma)^2      in [0.80, 1.25]   (honest: 1)
Also reported, not part of the mark:
  *_cal     the same after one scale per length, fitted on held-out replay
  const     a sigma that only knows feature and length (RMS on held-out
            replay). If the learned sigma does not beat its likelihood, it has
            learned nothing about the state or the macro.
  image     std of decoded samples against the real image error, per pixel

  python -m dreamerv3.paper1.stage4 --env crafter --run RUN --model DIR --out DIR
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
from dreamerv3.paper1 import stage2  # noqa: E402

LENGTHS = stage2.LENGTHS
SMIN, SMAX = 0.01, 5.0  # in units of the feature's own standard deviation
COV, RATIO = (0.63, 0.73), (0.80, 1.25)


class SigmaJump(stage2.Jump):

  def __init__(self, mean_params, *args, width=1024, blocks=2, seed=0, **kw):
    super().__init__(*args, seed=seed, **kw)
    jax, jnp = self.jax, self.jnp
    din = 2 * self.D + self.S * self.C + self.M_d + self.nbins
    key = iter(jax.random.split(jax.random.PRNGKey(seed + 77), 32))
    lin = lambda i, o, s=1.0: dict(
        w=s * jax.random.normal(next(key), (i, o)) / np.sqrt(i),
        b=jnp.zeros(o))
    W = width
    sig = dict(inp=lin(din, W),
               blocks=[dict(a=lin(W, 2 * W), b=lin(2 * W, W, 0.1),
                            g=jnp.ones(W)) for _ in range(blocks)],
               norm=jnp.ones(W), out=lin(W, self.D, 0.1))
    sig['out']['b'] = sig['out']['b'] + np.log(0.3)
    self.params = dict(mean=jax.tree.map(jnp.asarray, mean_params), sig=sig)

  @property
  def M_d(self):
    return stage2.M * self.d

  def full(self, p, h, z, code):
    """-> predicted h, z logits, log sigma (units of sd). Mean is frozen."""
    jax, jnp = self.jax, self.jnp
    h2, lg = jax.lax.stop_gradient(self.apply(p['mean'], h, z, code))
    f = lambda q, x: x @ q['w'] + q['b']
    rms = lambda g, x: g * x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
    nrm = lambda x: jnp.clip((x - self.mean) / self.sd, -10, 10)
    zoh = jax.nn.one_hot(z, self.C).reshape(len(z), -1)
    q = p['sig']
    x = f(q['inp'], jnp.concatenate([nrm(h), nrm(h2), zoh, code], -1))
    for b in q['blocks']:
      x = x + f(b['b'], jax.nn.silu(f(b['a'], rms(b['g'], x))))
    ls = f(q['out'], rms(q['norm'], x))
    lo, hi = np.log(SMIN), np.log(SMAX)
    ls = lo + jax.nn.softplus(ls - lo)
    ls = hi - jax.nn.softplus(hi - ls)
    return h2, lg, ls

  def losses(self, p, h, z, acts, L, h2, z2):
    # printed by fit() as "h" (likelihood) and "z" (coverage, no gradient)
    jnp = self.jnp
    ph, _, ls = self.full(p, h, z, self.code(acts, L))
    e = (h2 - ph) / self.sd * jnp.exp(-ls)
    return (0.5 * e ** 2 + ls).mean(-1), (jnp.abs(e) < 1).mean(-1) * 1.0

  def predict3(self, h, z, acts, L):
    jnp = self.jnp
    if not hasattr(self, '_p3'):
      self._p3 = self.jax.jit(
          lambda p, h, z, a, L: self.full(p, h, z, self.code(a, L)))
    out = []
    for i in range(0, len(h), 1024):
      s = slice(i, i + 1024)
      out.append([np.asarray(x) for x in self._p3(
          self.params, jnp.asarray(h[s], jnp.float32), jnp.asarray(z[s]),
          jnp.asarray(acts[s]), jnp.asarray(L[s]))])
    return [np.concatenate(x) for x in zip(*out)]


def at_length(d, J, cand, room, L, n):
  """The first n candidate starts with room for L steps, and their jumps."""
  ok = room[cand[:, 0], cand[:, 1]] >= L
  b, t = cand[ok][:n].T
  T = d['first'].shape[1]
  tt = np.minimum(t[:, None] + np.arange(J.maxL)[None], T - 1)
  acts = d['avec'][b[:, None], tt] * (np.arange(J.maxL) < L)[None, :, None]
  h, lg, ls = J.predict3(d['deter'][b, t], d['stoch'][b, t], acts,
                         np.full(len(b), L, np.int32))
  return b, t, h, lg, ls


def calibration(J, te, va, sd, n):
  """Honesty of sigma at every length, on test episodes."""
  out, curves = {}, {}
  rng = np.random.default_rng(0)
  cands = []
  for d in (te, va):
    room = stage2.room_of(d['first'])
    c = np.argwhere(room >= 1)
    cands.append((c[rng.permutation(len(c))], room))
  for L in LENGTHS:
    b, t, h, _, ls = at_length(va, J, *cands[1], L, n)
    ev = (va['deter'][b, t + L].astype(np.float32) - h) / sd
    scale = float(np.sqrt((ev ** 2 * np.exp(-2 * ls)).mean()))
    const = np.maximum(np.sqrt((ev ** 2).mean(0)), SMIN)  # [D]
    b, t, h, lg, ls = at_length(te, J, *cands[0], L, n)
    e = (te['deter'][b, t + L].astype(np.float32) - h) / sd
    s = np.exp(ls)
    score = lambda s: dict(
        coverage=float((np.abs(e) < s).mean()),
        coverage2=float((np.abs(e) < 2 * s).mean()),
        ratio=float(((e / s) ** 2).mean()),
        nll=float((0.5 * (e / s) ** 2 + np.log(s)).mean()))
    row = dict(n=len(b), rms_error=float(np.sqrt((e ** 2).mean())),
               mean_sigma=float(s.mean()), scale=scale, raw=score(s),
               cal=score(s * scale), const=score(const[None] + 0 * s))
    # per feature: share of features whose own coverage is off by > 0.10
    fc = (np.abs(e) < s).mean(0)
    row['features_off'] = float((np.abs(fc - 0.6827) > 0.10).mean())
    # does sigma rank the features / the starts by their real error?
    rk = lambda x: np.argsort(np.argsort(x)).astype(float)
    cor = lambda x, y: float(np.corrcoef(rk(x), rk(y))[0, 1])
    row['rank_features'] = cor(np.sqrt((s ** 2).mean(0)),
                               np.sqrt((e ** 2).mean(0)))
    row['rank_starts'] = cor(np.sqrt((s ** 2).mean(1)),
                             np.sqrt((e ** 2).mean(1)))
    # z: how often the most likely class is right, against its probability
    pz = stage2.softmax(lg)
    row['z_conf'] = float(pz.max(-1).mean())
    row['z_acc'] = float((pz.argmax(-1) == te['stoch'][b, t + L]).mean())
    r = row['raw']
    row['pass'] = bool(COV[0] <= r['coverage'] <= COV[1] and
                       RATIO[0] <= r['ratio'] <= RATIO[1])
    out[str(L)] = row
    # reliability curve: real error inside 20 equal groups of sigma
    o = np.argsort(s.ravel())
    g = np.array_split(o, 20)
    curves[f'rel_s_{L}'] = np.array(
        [np.sqrt((s.ravel()[i] ** 2).mean()) for i in g])
    curves[f'rel_e_{L}'] = np.array(
        [np.sqrt((e.ravel()[i] ** 2).mean()) for i in g])
    curves[f'feat_s_{L}'] = np.sqrt((s ** 2).mean(0))
    curves[f'feat_e_{L}'] = np.sqrt((e ** 2).mean(0))
    print(L, json.dumps(row), flush=True)
  return out, curves


def images(env, wm, J, sd, n=256, K=16, seed=2):
  """Decode K samples of (h, z) per jump: is the picture unsure where wrong?"""
  from dreamerv3.paper1 import stage2_images
  d, key = stage2_images.collect(wm, 16, 700, seed=seed)
  d['avec'] = stage2.action_vec(env, d['action'])
  C = int(d['classes'])
  room = stage2.room_of(d['first'])
  rng = np.random.default_rng(0)
  c = np.argwhere(room >= 128)
  ex = c[rng.permutation(len(c))[:3]]  # examples: random, not picked by eye
  c = np.argwhere(room >= 1)
  cand = np.concatenate([ex, c[rng.permutation(len(c))]])
  img = lambda h, z: wm.decode(np.asarray(h, np.float32), z)[key]
  res, tiles = {}, {}
  for L in (1, 8, 32, 128):
    b, t, h, lg, ls = at_length(d, J, cand, room, L, n)
    pz = stage2.softmax(lg)
    cum = pz.cumsum(-1)
    xs = []
    for _ in range(K):
      hs = np.clip(h + sd * np.exp(ls) * rng.standard_normal(h.shape), -1, 1)
      zs = (rng.random((*cum.shape[:2], 1)) > cum).sum(-1).clip(0, C - 1)
      xs.append(img(hs, np.eye(C, dtype=np.float32)[zs]))
    xs = np.stack(xs)
    guess, std = img(h, pz), np.sqrt(xs.var(0, ddof=1).mean(-1))
    X = d['image'][b, t + L].astype(np.float32) / 255
    err = np.sqrt(((guess - X) ** 2).mean(-1))
    per = [np.corrcoef(a.ravel(), q.ravel())[0, 1]
           for a, q in zip(std, err) if a.std() > 0 and q.std() > 0]
    res[str(L)] = dict(n=len(b), pixel_corr=float(np.mean(per)),
                       mean_std=float(std.mean()), rms_err=float(
                           np.sqrt((err ** 2).mean())))
    print('image', L, res[str(L)], flush=True)
    u8 = lambda x: (np.clip(x[:3], 0, 1) * 255).astype(np.uint8)
    tiles.update({f'real_{L}': u8(X), f'guess_{L}': u8(guess),
                  f'std_{L}': std[:3].astype(np.float32),
                  f'err_{L}': err[:3].astype(np.float32),
                  'start': d['image'][b[:3], t[:3]]})
  return res, tiles


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--model', required=True, help='stage-3 output directory')
  p.add_argument('--out', required=True)
  p.add_argument('--chunks', type=int, default=1000)
  p.add_argument('--steps', type=int, default=30000)
  p.add_argument('--n', type=int, default=2048)
  p.add_argument('--seed', type=int, default=0)
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  ld = lambda f: {k: v for k, v in np.load(f'{a.model}/{f}').items()}
  tr = ld(f'train_{a.env}_c{a.chunks}.npz')
  te = ld(f'test_{a.env}_32x1500.npz')
  for d in (tr, te):
    d['avec'] = stage2.action_vec(a.env, d['action'])
  with open(f'{a.model}/stage2_{a.env}_macro_s{a.seed}.pkl', 'rb') as f:
    ck = pickle.load(f)
  sd = np.asarray(ck['sd'], np.float32)
  J = SigmaJump(ck['params'], 'macro', tr['deter'].shape[-1],
                tr['stoch'].shape[-1], int(te['classes']),
                tr['avec'].shape[-1], ck['mean'], sd, seed=a.seed)
  name = f'{a.out}/stage4_{a.env}_s{a.seed}'
  res = dict(env=a.env, args=vars(a), hist=J.fit(tr, a.steps, seed=a.seed))
  with open(name + '.pkl', 'wb') as f:
    pickle.dump(J.jax.tree.map(np.asarray, J.params['sig']), f)
  nval = max(1, len(tr['first']) // 20)  # the chunks fit() never trains on
  va = {k: v[:nval] for k, v in tr.items()}
  res['L'], curves = calibration(J, te, va, sd, a.n)
  np.savez_compressed(name + '_curves.npz', **curves)
  with open(name + '.json', 'w') as f:
    json.dump(res, f, indent=1)
  print('PASS' if all(r['pass'] for r in res['L'].values()) else 'FAIL',
        {L: r['pass'] for L, r in res['L'].items()}, flush=True)
  t0 = time.time()
  from dreamerv3.paper1.wm import WM
  res['image'], tiles = images(a.env, WM(a.run), J, sd)
  np.savez_compressed(name + '_images.npz', **tiles)
  with open(name + '.json', 'w') as f:
    json.dump(res, f, indent=1)
  print(f'images {time.time() - t0:.0f}s')


if __name__ == '__main__':
  main()
