"""Stages 2 and 3: one jump (a point estimate) instead of L world-model steps.

  s_{t+L} ~ f(s_t, actions t..t+L-1, L),   s = (deter, stoch)

--input raw    stage 2: the exact actions, zero padded to M = 8 steps (L <= 8)
--input macro  stage 3: the macro code (length bin k, M x d cosine coefs),
               any L up to 128; only the bin is given, never the exact L

Training pairs: the newest replay chunks of the world model's own run, filtered
through the frozen world model. Test: fresh episodes of the trained policy (seed
1, true positions recorded), never used for training the jump or the probes.
Probes are fit on the stage-0 collection (seed 0).

Compared at the same test starts, all read through the same MLP probe:
  jump         one forward pass
  step         WM stepped L times with the true actions, one sample
  step_mean    the same, probe outputs averaged over K samples (a stronger
               baseline: one sample carries sampling noise, the jump does not)
  post         probe on the real state at t+L (floor)
  stay         probe on the real state at t (the fair "nothing changed" line)

PASS MARK, fixed before the first run: for every L <= 8, mean probe error of
the jump <= 1.05 x `step`. step_mean is reported next to it. Note that at L = 1
the WM's deter is exact by construction (it IS the WM's transition), so there
the jump can tie in probe error but never win in latent error.

  python -m dreamerv3.paper1.stage2 --env crafter --run RUN --stage0 DIR \
      --out DIR --input raw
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
from dreamerv3.paper1 import macro, stage0  # noqa: E402

M = 8
LMAX = 128
WARM = 32  # replay steps dropped at the start of each chunk (stale carry)
LENGTHS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
DISCRETE = {'pinpad': 5, 'breakout': 4, 'crafter': 17}


# ------------------------------------------------------------------ data

def action_vec(env, a):
  """Actions as the macro sees them: one-hot, or clipped to what the env ran."""
  if env in DISCRETE:
    return np.eye(DISCRETE[env], dtype=np.float32)[a.astype(int)]
  return np.clip(a, -1, 1).astype(np.float32)


def room_of(first):
  """Steps ahead available from each t before a reset or the end. [B, T]"""
  B, T = first.shape
  room = np.zeros((B, T), np.int32)
  for t in range(T - 2, -1, -1):
    room[:, t] = np.where(first[:, t + 1], 0, room[:, t + 1] + 1)
  return room


def replay_dir(run):
  a = os.path.join(run, 'logdir', 'replay')
  return a if os.path.isdir(a) else os.path.join(run, 'replay')


def replay_states(wm, run, chunks, batch=8):
  """Newest full chunks -> posterior states under the final world model."""
  rd = replay_dir(run)
  names = [f for f in sorted(os.listdir(rd)) if f.endswith('-1024.npz')]
  names = names[-chunks:]
  keys = list(wm.obs_space)
  out = {k: [] for k in ('deter', 'stoch', 'action', 'first')}
  t0 = time.time()
  for i in range(0, len(names) - batch + 1, batch):
    zs = []
    for f in names[i:i + batch]:
      with np.load(os.path.join(rd, f)) as z:
        zs.append({k: z[k] for k in
                   (*keys, 'action', 'dyn/deter', 'dyn/stoch')})
    d = {k: np.stack([z[k] for z in zs]) for k in zs[0]}
    deter, stoch = wm.filter(
        {k: d[k] for k in keys}, {'action': d['action']},
        dict(deter=d['dyn/deter'][:, 0], stoch=d['dyn/stoch'][:, 0]))
    out['deter'].append(deter[:, WARM:])
    out['stoch'].append(stoch[:, WARM:])
    out['action'].append(d['action'][:, WARM:])
    out['first'].append(d['is_first'][:, WARM:])
    if i % (batch * 25) == 0:
      print(f'  filter {i}/{len(names)} {time.time() - t0:.0f}s', flush=True)
  return {k: np.concatenate(v) for k, v in out.items()}


def cached(path, fn):
  if os.path.exists(path):
    with np.load(path) as z:
      return {k: z[k] for k in z.files}
  d = fn()
  tmp = path + f'.tmp{os.getpid()}.npz'
  np.savez(tmp, **d)
  os.replace(tmp, path)
  return d


# ----------------------------------------------------------------- model

def tables():
  """Per length: DCT-II encoder [LMAX+1, M, LMAX] and length bin index."""
  enc = np.zeros((LMAX + 1, M, LMAX), np.float32)
  bins = np.zeros(LMAX + 1, np.int32)
  w = np.where(np.arange(M) == 0, 1.0, 2.0)
  for L in range(1, LMAX + 1):
    enc[L, :, :L] = (w[:, None] / L) * macro._basis(L, M).T
    bins[L] = macro.bin_of(L, M, LMAX)[0]
  return enc, bins


class Jump:
  """Residual MLP on (h, z, action code); GRU-like gate on h, then z | h."""

  def __init__(self, kind, D, S, C, d, mean, sd, width=1024, blocks=4, seed=0):
    import jax
    import jax.numpy as jnp
    self.jax, self.jnp = jax, jnp
    self.kind, self.D, self.S, self.C, self.d = kind, D, S, C, d
    enc, bins = tables()
    self.enc, self.bins = jnp.asarray(enc), jnp.asarray(bins)
    self.nbins = int(bins.max()) + 1
    self.mean, self.sd = jnp.asarray(mean), jnp.asarray(sd)
    self.maxL = M if kind == 'raw' else LMAX
    # bin ranges, to sample bins uniformly and then a length inside the bin
    edges = macro.bin_edges(M, LMAX)
    nb = M if kind == 'raw' else self.nbins
    self.lo = jnp.asarray(edges[:nb])
    self.hi = jnp.asarray(np.minimum(edges[1:nb + 1] - 1, LMAX))
    din = D + S * C + M * d + self.nbins
    key = iter(jax.random.split(jax.random.PRNGKey(seed), 64))
    lin = lambda i, o, s=1.0: dict(
        w=s * jax.random.normal(next(key), (i, o)) / np.sqrt(i),
        b=jnp.zeros(o))
    W = width
    self.params = dict(
        inp=lin(din, W),
        blocks=[dict(a=lin(W, 2 * W), b=lin(2 * W, W, 0.1),
                     g=jnp.ones(W)) for _ in range(blocks)],
        norm=jnp.ones(W), cand=lin(W, D, 0.1), gate=lin(W, D, 0.1),
        z1=lin(W + D, W), z2=lin(W, S * C, 0.1))

  def code(self, acts, L):
    """acts [B, maxL, d], zero after L -> [B, M * d + nbins]."""
    jnp = self.jnp
    if self.kind == 'raw':
      c = acts
    else:
      c = jnp.einsum('bmj,bjd->bmd', self.enc[L][:, :, :acts.shape[1]], acts)
    oh = self.jax.nn.one_hot(self.bins[L], self.nbins)
    return jnp.concatenate([c.reshape(len(c), -1), oh], -1)

  def apply(self, p, h, z, code):
    """h [B, D], z [B, S] int -> h' [B, D], logits [B, S, C]."""
    jax, jnp = self.jax, self.jnp
    f = lambda q, x: x @ q['w'] + q['b']
    rms = lambda g, x: g * x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
    zoh = jax.nn.one_hot(z, self.C).reshape(len(z), -1)
    hn = jnp.clip((h - self.mean) / self.sd, -10, 10)
    x = f(p['inp'], jnp.concatenate([hn, zoh, code], -1))
    for b in p['blocks']:
      x = x + f(b['b'], jax.nn.silu(f(b['a'], rms(b['g'], x))))
    x = rms(p['norm'], x)
    u = jax.nn.sigmoid(f(p['gate'], x))
    h2 = u * jnp.tanh(f(p['cand'], x)) + (1 - u) * h
    h2n = jnp.clip((h2 - self.mean) / self.sd, -10, 10)
    y = jax.nn.silu(f(p['z1'], jnp.concatenate([x, h2n], -1)))
    return h2, f(p['z2'], y).reshape(len(z), self.S, self.C)

  def losses(self, p, h, z, acts, L, h2, z2):
    jax, jnp = self.jax, self.jnp
    ph, lg = self.apply(p, h, z, self.code(acts, L))
    lh = (((ph - h2) / self.sd) ** 2).mean(-1)
    lz = -jnp.take_along_axis(
        jax.nn.log_softmax(lg), z2[..., None].astype(jnp.int32), -1)
    return lh, lz[..., 0].mean(-1)

  def fit(self, data, steps, batch=1024, lr=3e-4, seed=0, log=2000):
    jax, jnp = self.jax, self.jnp
    B, T = data['first'].shape
    nval = max(1, B // 20)
    room = room_of(data['first'])
    valid = lambda r: np.stack(np.nonzero(r >= 1), 1).astype(np.int32)
    itr = jnp.asarray(valid(room[nval:]) + np.array([nval, 0], np.int32))
    iva = jnp.asarray(valid(room[:nval]))
    dd = dict(h=jnp.asarray(data['deter']), z=jnp.asarray(data['stoch']),
              a=jnp.asarray(data['avec']), room=jnp.asarray(room))
    maxL, ar = self.maxL, jnp.arange(self.maxL)

    def draw(dd, idx, key):
      k1, k2, k3 = jax.random.split(key, 3)
      bt = idx[jax.random.randint(k1, (batch,), 0, len(idx))]
      b, t = bt[:, 0], bt[:, 1]
      r = jnp.minimum(dd['room'][b, t], maxL)
      # uniform over bins that fit the room, then uniform inside the bin
      nfit = (self.lo[None] <= r[:, None]).sum(1)
      k = (jax.random.uniform(k2, (batch,)) * nfit).astype(jnp.int32)
      k = jnp.minimum(k, nfit - 1)
      lo, hi = self.lo[k], jnp.minimum(self.hi[k], r)
      L = lo + (jax.random.uniform(k3, (batch,)) *
                (hi - lo + 1)).astype(jnp.int32)
      L = jnp.minimum(L, hi)
      tt = jnp.minimum(t[:, None] + ar[None], T - 1)
      acts = dd['a'][b[:, None], tt] * (ar[None] < L[:, None])[..., None]
      f = jnp.float32
      return (f(dd['h'][b, t]), dd['z'][b, t], acts, L,
              f(dd['h'][b, t + L]), dd['z'][b, t + L])

    def loss(p, x):
      lh, lz = self.losses(p, *x)
      return (lh + lz).mean(), (lh.mean(), lz.mean())

    @jax.jit
    def upd(p, m, v, i, key, dd, idx):
      x = draw(dd, idx, key)
      (_, aux), g = jax.value_and_grad(loss, has_aux=True)(p, x)
      n = jnp.sqrt(sum((y ** 2).sum() for y in jax.tree.leaves(g)))
      g = jax.tree.map(lambda y: y * jnp.minimum(1, 10 / (n + 1e-8)), g)
      m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
      v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
      c1, c2 = 1 - 0.9 ** (i + 1), 1 - 0.999 ** (i + 1)
      r = lr * jnp.minimum(1, (i + 1) / 1000) * \
          0.5 * (1 + jnp.cos(jnp.pi * i / steps))
      p = jax.tree.map(
          lambda a, b, c: a - r * (b / c1) / (jnp.sqrt(c / c2) + 1e-8),
          p, m, v)
      return p, m, v, aux

    @jax.jit
    def ev(p, key, dd, idx):
      return loss(p, draw(dd, idx, key))[1]

    p = self.params
    m = jax.tree.map(jnp.zeros_like, p)
    v = jax.tree.map(jnp.zeros_like, p)
    key = jax.random.PRNGKey(seed + 1)
    t0, hist = time.time(), []
    for i in range(steps):
      key, k = jax.random.split(key)
      p, m, v, aux = upd(p, m, v, i, k, dd, itr)
      if i % log == 0 or i == steps - 1:
        va = np.mean([[float(x) for x in ev(
            p, jax.random.PRNGKey(10_000 + j), dd, iva)] for j in range(8)], 0)
        row = [i, float(aux[0]), float(aux[1]), *va.tolist()]
        hist.append(row)
        print('  step %d train h %.4f z %.4f | val h %.4f z %.4f | %.0fs' % (
            *row, time.time() - t0), flush=True)
    self.params = p
    return hist

  def predict(self, h, z, acts, L):
    jnp = self.jnp
    if not hasattr(self, '_pred'):
      self._pred = self.jax.jit(
          lambda p, h, z, a, L: self.apply(p, h, z, self.code(a, L)))
    hs, ls = [], []
    for i in range(0, len(h), 1024):
      s = slice(i, i + 1024)
      a, b = self._pred(self.params, jnp.asarray(h[s], jnp.float32),
                        jnp.asarray(z[s]), jnp.asarray(acts[s]),
                        jnp.asarray(L[s]))
      hs.append(np.asarray(a))
      ls.append(np.asarray(b))
    return np.concatenate(hs), np.concatenate(ls)


# ------------------------------------------------------------------ eval

def step_rollouts(wm, te, bs, ts, K):
  """WM stepped with the true actions; states at LENGTHS only. [K, N, nL, .]"""
  T = te['first'].shape[1]
  oh = np.eye(int(te['classes']), dtype=np.float32)
  idx = np.array(LENGTHS) - 1
  H, Z = [], []
  for _ in range(K):
    h, z = [], []
    for i in range(0, len(bs), 64):
      b, t = bs[i:i + 64], ts[i:i + 64]
      pad = 64 - len(b)  # fixed batch: one compile
      b, t = np.pad(b, (0, pad), 'edge'), np.pad(t, (0, pad), 'edge')
      tt = np.minimum(t[:, None] + np.arange(LMAX)[None], T - 1)
      o = wm.imagine(dict(deter=te['deter'][b, t].astype(np.float32),
                          stoch=oh[te['stoch'][b, t]]),
                     {'action': te['action'][b[:, None], tt]})
      n = 64 - pad
      h.append(o['deter'][:n, idx].astype(np.float16))
      z.append(o['stoch'][:n, idx].argmax(-1).astype(np.uint8))
    H.append(np.concatenate(h))
    Z.append(np.concatenate(z))
  return np.stack(H), np.stack(Z)


def softmax(x):
  x = np.exp(x - x.max(-1, keepdims=True))
  return x / x.sum(-1, keepdims=True)


def boot_ratio(a, b, groups, n=2000, seed=0):
  """95% CI of mean(a) / mean(b), resampling whole test envs."""
  rng = np.random.default_rng(seed)
  u = np.unique(groups)
  sa = np.array([a[groups == g].sum() for g in u])
  sb = np.array([b[groups == g].sum() for g in u])
  j = rng.integers(0, len(u), (n, len(u)))
  r = sa[j].sum(1) / np.maximum(sb[j].sum(1), 1e-12)
  return np.percentile(r, [2.5, 97.5]).tolist()


def evaluate(env, jump, te, P, starts, roll, sd):
  bs, ts, room = starts
  SH, SZ = roll
  oh = np.eye(int(te['classes']), dtype=np.float32)
  X = lambda h, z: np.concatenate(
      [np.asarray(h, np.float32), oh[z].reshape(*z.shape[:-1], -1)], -1)
  names = stage0.err_names(env)
  out = {}
  for li, L in enumerate(LENGTHS):
    if L > jump.maxL:
      break
    ok = room >= L
    ok[ok] &= ~np.isnan(te['pos'][bs[ok], ts[ok] + L]).any(-1)
    if ok.sum() < 64:
      continue
    b, t = bs[ok], ts[ok]
    Y = te['pos'][b, t + L]
    tt = np.minimum(t[:, None] + np.arange(jump.maxL)[None],
                    te['first'].shape[1] - 1)
    acts = te['avec'][b[:, None], tt] * \
        (np.arange(jump.maxL) < L)[None, :, None]
    h0, z0 = te['deter'][b, t], te['stoch'][b, t]
    h1, z1 = te['deter'][b, t + L].astype(np.float32), te['stoch'][b, t + L]
    jh, jl = jump.predict(h0, z0, acts, np.full(len(b), L, np.int32))
    jz = jl.argmax(-1)
    sh, sz = SH[:, ok, li], SZ[:, ok, li]
    ps = np.stack([P(X(h, z)) for h, z in zip(sh, sz)])
    e = dict(
        jump=stage0.errors(env, P(X(jh, jz)), Y),
        step=np.mean([stage0.errors(env, p, Y) for p in ps], 0),
        step_mean=stage0.errors(env, ps.mean(0), Y),
        post=stage0.errors(env, P(X(h1, z1)), Y),
        # where the jump's error sits: in its h, in its z, or in the argmax
        jump_h_real_z=stage0.errors(env, P(X(jh, z1)), Y),
        real_h_jump_z=stage0.errors(env, P(X(h1, jz)), Y),
        jump_soft_z=stage0.errors(env, P(np.concatenate(
            [jh, softmax(jl).reshape(len(jh), -1)], -1)), Y),
        stay=stage0.errors(env, P(X(h0, z0)), Y))
    nm = lambda h: (((np.asarray(h, np.float32) - h1) / sd) ** 2).mean(-1)
    lat = dict(jump=nm(jh), step=np.mean([nm(h) for h in sh], 0),
               step_mean=nm(sh.astype(np.float32).mean(0)), stay=nm(h0))
    row = dict(n=int(ok.sum()), envs=int(len(np.unique(b))))
    row['probe'] = {k: dict(zip(names, v.mean(0).tolist()))
                    for k, v in e.items()}
    row['latent'] = {k: float(v.mean()) for k, v in lat.items()}
    row['stoch_acc'] = dict(
        jump=float((jz == z1).mean()), step=float((sz == z1[None]).mean()),
        stay=float((z0 == z1).mean()))
    row['ratio'] = {}
    for base in ('step', 'step_mean'):
      for c, nme in enumerate(names):
        x, y = e['jump'][:, c], e[base][:, c]
        row['ratio'][f'{nme}/{base}'] = [
            float(x.mean() / max(y.mean(), 1e-12)), *boot_ratio(x, y, b)]
      x, y = lat['jump'], lat[base]
      row['ratio'][f'latent/{base}'] = [
          float(x.mean() / max(y.mean(), 1e-12)), *boot_ratio(x, y, b)]
    out[str(L)] = row
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--stage0', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--input', default='raw,macro')
  p.add_argument('--chunks', type=int, default=1000)
  p.add_argument('--steps', type=int, default=50000)
  p.add_argument('--starts', type=int, default=2048)
  p.add_argument('--samples', type=int, default=8)
  p.add_argument('--testB', type=int, default=32)
  p.add_argument('--testT', type=int, default=1500)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--load', default='', help='evaluate a saved run directory')
  p.add_argument('--M', type=int, default=8,
                 help='cosine coefficients in the macro code (8; 128 = lossless)')
  a = p.parse_args()
  global M
  M = a.M
  os.makedirs(a.out, exist_ok=True)
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run)
  tr = cached(f'{a.out}/train_{a.env}_c{a.chunks}.npz',
              lambda: replay_states(wm, a.run, a.chunks))
  te = cached(f'{a.out}/test_{a.env}_{a.testB}x{a.testT}.npz',
              lambda: stage0.collect(wm, a.env, a.testB, a.testT, seed=1))
  print('train', tr['deter'].shape, 'test', te['deter'].shape, flush=True)
  with np.load(f'{a.stage0}/stage0_{a.env}.npz') as z:
    s0 = {k: z[k] for k in z.files}
  ok = ~np.isnan(s0['pos']).any(-1)
  P = stage0.MLP().fit(stage0.feats(s0)[ok], s0['pos'][ok])
  for d in (tr, te):
    d['avec'] = action_vec(a.env, d['action'])
  flat = tr['deter'].reshape(-1, tr['deter'].shape[-1])[::50].astype(np.float32)
  mean, sd = flat.mean(0), np.maximum(flat.std(0), 0.05)

  # One set of test starts for every method and length.
  room = room_of(te['first'])
  cand = np.stack(np.nonzero((room >= 1) & ~np.isnan(te['pos']).any(-1)), 1)
  rng = np.random.default_rng(0)
  cand = cand[rng.permutation(len(cand))[:a.starts]]
  bs, ts = cand[:, 0], cand[:, 1]
  t0 = time.time()
  roll = step_rollouts(wm, te, bs, ts, a.samples)
  print(f'rollouts {time.time() - t0:.0f}s', flush=True)

  for kind in a.input.split(','):
    print(f'== {a.env} {kind}', flush=True)
    J = Jump(kind, tr['deter'].shape[-1], tr['stoch'].shape[-1],
             int(te['classes']), tr['avec'].shape[-1], mean, sd, seed=a.seed)
    if a.load:
      with open(f'{a.load}/stage2_{a.env}_{kind}_s{a.seed}.pkl', 'rb') as f:
        J.params = pickle.load(f)['params']
      hist = []
    else:
      hist = J.fit(tr, a.steps, seed=a.seed)
    res = dict(env=a.env, run=a.run, input=kind, args=vars(a), hist=hist, M=M,
               L=evaluate(a.env, J, te, P, (bs, ts, room[bs, ts]), roll, sd))
    name = f'{a.out}/stage2_{a.env}_{kind}_s{a.seed}'
    with open(name + '.json', 'w') as f:
      json.dump(res, f, indent=1)
    with open(name + '.pkl', 'wb') as f:
      pickle.dump(dict(params=wm.jax.tree.map(np.asarray, J.params),
                       mean=mean, sd=sd, kind=kind, M=M), f)
    for L, r in res['L'].items():
      print(L, r['n'], json.dumps(r['probe']), json.dumps(
          {k: [round(x, 3) for x in v] for k, v in r['ratio'].items()}),
          flush=True)


if __name__ == '__main__':
  main()
