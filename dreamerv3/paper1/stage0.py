"""Stage 0: offline harness and position probes on a trained world model.

Per environment:
  1. collect: run B real envs (same wrappers as training) with the trained
     policy for T steps, filter every observation through the WM, and save
     the posterior state (deter + stoch), the action and the true position.
  2. probe: fit ridge and MLP probes state -> position on 80% of the envs,
     test on the rest (R^2, RMSE in env units, vs predicting the mean).
  3. openloop: from test-set states, imagine L steps with the TRUE actions
     and read the position off the imagined state with the probe. Compare
     with the probe on the real posterior at t+L (probe ceiling) and with
     "stay where you were" (pos at t). This is the stepwise-WM baseline the
     jump model (stage 2) must match at a fraction of the compute.

  python -m dreamerv3.paper1.stage0 --env crafter --run RUN_DIR --out DIR
"""

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

LENGTHS = [1, 2, 4, 8, 16, 32, 64, 128]


# ------------------------------------------------------------- positions

def inner(env, cls):
  e = env
  for _ in range(20):
    if type(e).__name__ == cls:
      return e
    e = getattr(e, 'env', None) or getattr(e, '_env', None)
    if e is None:
      break
  raise ValueError(f'{cls} not found in wrapper chain')


def pos_fn(name, env):
  """Return f() -> position vector, and the target names."""
  if name == 'pinpad':
    e = inner(env, 'PinPad')
    return lambda: np.array(e.player, float), ['x', 'y']
  if name == 'cartpole':
    ph = inner(env, 'DMC')._dmenv.physics

    def f():
      th = float(ph.named.data.qpos['hinge_1'][0])
      return np.array([float(ph.named.data.qpos['slider'][0]),
                       np.sin(th), np.cos(th)])
    return f, ['x', 'sin', 'cos']
  if name == 'antmaze':
    e = inner(env, 'LocoNav')
    # composer rebuilds physics on reset: look it up on every call.
    return (lambda: np.array(
        e._env._dmenv.physics.bind(e._walker.root_body).xpos[:2], float),
        ['x', 'y'])
  if name == 'crafter':
    # Absolute xy is not in the (egocentric) image, so also probe what IS:
    # the material mix of the 9x7 local view around the player.
    e = inner(env, 'Crafter')._env
    nmat = 13  # None + 12 crafter materials

    def f():
      w, (x, y) = e._world, e._player.pos
      mm = np.pad(w._mat_map, 8)
      win = mm[x + 8 - 4: x + 8 + 5, y + 8 - 3: y + 8 + 4]
      frac = np.bincount(win.ravel(), minlength=nmat)[:nmat] / win.size
      return np.concatenate([[x, y], frac]).astype(float)
    return f, ['x', 'y'] + [f'mat{i}' for i in range(nmat)]
  if name == 'breakout':
    ale = inner(env, 'Atari').ale

    def f():
      row = ale.getScreenGrayscale()[190, 8:152]
      xs = np.nonzero(row)[0]
      return np.array([float(xs.mean()) if len(xs) else np.nan])
    return f, ['x']
  raise ValueError(name)


def angle_err(p, t):
  """cartpole: pole angle error (rad) from predicted vs true (sin, cos)."""
  a = np.arctan2(p[..., 1], p[..., 2]) - np.arctan2(t[..., 1], t[..., 2])
  return np.abs((a + np.pi) % (2 * np.pi) - np.pi)


# --------------------------------------------------------------- collect

def collect(wm, name, B, T, seed):
  from dreamerv3 import main as dmain
  envs = [dmain.make_env(wm.config, 1000 + seed * 100 + i) for i in range(B)]
  pfs = [pos_fn(name, e)[0] for e in envs]
  names = pos_fn(name, envs[0])[1]
  carry = wm.init(B)
  obs = [e.step({'action': e.act_space['action'].sample(), 'reset': True})
         for e in envs]
  rec = {k: [] for k in ('deter', 'stoch', 'action', 'pos', 'first', 'rew')}
  t0 = time.time()
  for t in range(T):
    ob = {k: np.stack([o[k] for o in obs]) for k in wm.obs_space}
    rec['pos'].append(np.stack([f() for f in pfs]))
    carry, act, feat = wm.step(carry, ob)
    rec['deter'].append(feat['deter'].astype(np.float16))
    rec['stoch'].append(feat['stoch'].argmax(-1).astype(np.uint8))
    rec['action'].append(act['action'])
    rec['first'].append(ob['is_first'])
    rec['rew'].append(ob['reward'])
    obs = [e.step({'action': act['action'][i], 'reset': bool(o['is_last'])})
           for i, (e, o) in enumerate(zip(envs, obs))]
    if t % 200 == 0:
      print(f'  collect {name} t={t} {time.time() - t0:.0f}s', flush=True)
  for e in envs:
    e.close()
  out = {k: np.stack(v, 1) for k, v in rec.items()}  # [B, T, ...]
  out['classes'] = np.array(feat['stoch'].shape[-1])
  out['names'] = np.array(names)
  return out


def feats(d, idx=None):
  deter = d['deter'].astype(np.float32)
  oh = np.eye(int(d['classes']), dtype=np.float32)[d['stoch']]
  oh = oh.reshape(*oh.shape[:-2], -1)
  return np.concatenate([deter, oh], -1)


# ----------------------------------------------------------------- probes

class Ridge:

  def fit(self, X, Y, lam=1.0):
    self.mx, self.sx = X.mean(0), np.maximum(X.std(0), 0.05)
    self.my = Y.mean(0)
    Z = np.clip((X - self.mx) / self.sx, -10, 10)
    A = Z.T @ Z + lam * len(Z) * 1e-3 * np.eye(Z.shape[1])
    self.W = np.linalg.solve(A, Z.T @ (Y - self.my))
    return self

  def __call__(self, X):
    return np.clip((X - self.mx) / self.sx, -10, 10) @ self.W + self.my


class MLP:
  """2x512 silu MLP, Adam, trained on standardised inputs/targets."""

  def fit(self, X, Y, steps=4000, lr=1e-3, seed=0):
    import jax
    import jax.numpy as jnp
    self.jax = jax
    self.mx, self.sx = X.mean(0), np.maximum(X.std(0), 0.05)
    self.my, self.sy = Y.mean(0), np.maximum(Y.std(0), 1e-3)
    Xn = jnp.asarray(np.clip((X - self.mx) / self.sx, -10, 10), jnp.float32)
    Yn = jnp.asarray((Y - self.my) / self.sy, jnp.float32)
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    h, din, dout = 512, X.shape[1], Y.shape[1]
    p = dict(
        w1=jax.random.normal(k[0], (din, h)) / np.sqrt(din), b1=jnp.zeros(h),
        w2=jax.random.normal(k[1], (h, h)) / np.sqrt(h), b2=jnp.zeros(h),
        w3=jax.random.normal(k[2], (h, dout)) * 0.01, b3=jnp.zeros(dout))

    def f(p, x):
      x = jax.nn.silu(x @ p['w1'] + p['b1'])
      x = jax.nn.silu(x @ p['w2'] + p['b2'])
      return x @ p['w3'] + p['b3']

    def loss(p, x, y):
      return ((f(p, x) - y) ** 2).mean()

    @jax.jit
    def upd(p, m, v, i, x, y):
      g = jax.grad(loss)(p, x, y)
      m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
      v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
      c1, c2 = 1 - 0.9 ** (i + 1), 1 - 0.999 ** (i + 1)
      p = jax.tree.map(
          lambda a, b, c: a - lr * (b / c1) / (jnp.sqrt(c / c2) + 1e-8),
          p, m, v)
      return p, m, v

    m = jax.tree.map(jnp.zeros_like, p)
    v = jax.tree.map(jnp.zeros_like, p)
    rng = np.random.default_rng(seed)
    for i in range(steps):
      j = rng.integers(0, len(Xn), 1024)
      p, m, v = upd(p, m, v, i, Xn[j], Yn[j])
    self.p, self.f = p, jax.jit(f)
    return self

  def __call__(self, X):
    out = []
    for i in range(0, len(X), 8192):
      x = np.clip((X[i:i + 8192] - self.mx) / self.sx, -10, 10)
      out.append(np.asarray(self.f(self.p, x.astype(np.float32))))
    return np.concatenate(out) * self.sy + self.my


def errors(name, P, Y):
  """Per-sample error in env units: euclid on position, or for cartpole
  [|dx|, |dangle|]."""
  if name == 'cartpole':
    return np.stack([np.abs(P[..., 0] - Y[..., 0]), angle_err(P, Y)], -1)
  if name == 'crafter':  # xy distance, total variation of the material mix
    return np.stack([np.linalg.norm(P[..., :2] - Y[..., :2], axis=-1),
                     0.5 * np.abs(P[..., 2:] - Y[..., 2:]).sum(-1)], -1)
  return np.linalg.norm(P - Y, axis=-1, keepdims=True)


def err_names(name):
  return {'cartpole': ['x_m', 'angle_rad'],
          'crafter': ['xy_dist', 'view_tv']}.get(name, ['dist'])


def split(d, frac=0.8):
  B = d['deter'].shape[0]
  ntr = max(1, int(round(B * frac)))
  return np.arange(ntr), np.arange(ntr, B)


def probe(name, d, res):
  tr, te = split(d)
  X = feats(d)
  Y = d['pos']
  ok = ~np.isnan(Y).any(-1)
  Xtr, Ytr = X[tr][ok[tr]], Y[tr][ok[tr]]
  Xte, Yte = X[te][ok[te]], Y[te][ok[te]]
  out = {'n_train': int(len(Xtr)), 'n_test': int(len(Xte))}
  base = errors(name, np.broadcast_to(Ytr.mean(0), Yte.shape), Yte).mean(0)
  out['mean_baseline'] = dict(zip(err_names(name), base.tolist()))
  probes = {}
  for kind, P in (('ridge', Ridge()), ('mlp', MLP())):
    P.fit(Xtr, Ytr)
    pr = P(Xte)
    e = errors(name, pr, Yte).mean(0)
    r2 = 1 - ((pr - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    out[kind] = dict(err=dict(zip(err_names(name), e.tolist())),
                     r2=dict(zip(d['names'].tolist(), r2.tolist())))
    probes[kind] = P
  res['probe'] = out
  return probes


# --------------------------------------------------------------- openloop

def openloop(name, wm, d, P, res, starts=256, seed=0):
  """Probe error after L imagined steps with the true actions."""
  _, te = split(d)
  T = d['deter'].shape[1]
  Lmax = max(LENGTHS)
  rng = np.random.default_rng(seed)
  # valid (b, t): no reset in (t, t + Lmax] and positions defined at t, t+L.
  cand = []
  for b in te:
    firsts = np.nonzero(d['first'][b])[0]
    for t in range(0, T - Lmax):
      nxt = firsts[firsts > t]
      room = (nxt[0] - 1 - t) if len(nxt) else (T - 1 - t)
      if room >= 1:
        cand.append((b, t, room))
  cand = [cand[i] for i in rng.permutation(len(cand))[:starts]]
  bs = np.array([c[0] for c in cand])
  ts = np.array([c[1] for c in cand])
  room = np.array([c[2] for c in cand])
  oh = np.eye(int(d['classes']), dtype=np.float32)
  dyn = dict(deter=d['deter'][bs, ts].astype(np.float32),
             stoch=oh[d['stoch'][bs, ts]])
  steps = np.clip(ts[:, None] + np.arange(Lmax)[None], 0, T - 1)
  acts = {'action': d['action'][bs[:, None], steps]}
  t0 = time.time()
  im = {}
  for i in range(0, len(bs), 64):  # chunk the batch
    o = wm.imagine({k: v[i:i + 64] for k, v in dyn.items()},
                   {k: v[i:i + 64] for k, v in acts.items()})
    for k, v in o.items():
      im.setdefault(k, []).append(v)
  im = {k: np.concatenate(v) for k, v in im.items()}
  ifeat = np.concatenate([im['deter'], im['stoch'].reshape(
      *im['stoch'].shape[:2], -1)], -1)  # [N, Lmax, F]
  X = feats(d)
  out = {'n_starts': int(len(bs)), 'seconds': time.time() - t0, 'L': {}}
  for L in LENGTHS:
    m = room >= L
    if m.sum() < 8:
      continue
    b, t = bs[m], ts[m]
    Ytrue = d['pos'][b, t + L]
    Y0 = d['pos'][b, t]
    ok = ~np.isnan(Ytrue).any(-1) & ~np.isnan(Y0).any(-1)
    row = {'n': int(ok.sum())}
    for kind, Pk in P.items():
      e_im = errors(name, Pk(ifeat[m, L - 1][ok]), Ytrue[ok]).mean(0)
      e_post = errors(name, Pk(X[b, t + L][ok]), Ytrue[ok]).mean(0)
      row[kind] = dict(imag=e_im.tolist(), post=e_post.tolist())
    row['stay'] = errors(name, Y0[ok], Ytrue[ok]).mean(0).tolist()
    # Latent gap: imagined vs posterior deter, relative to deter norm.
    post_d = d['deter'][b, t + L].astype(np.float32)
    row['deter_rel'] = float(
        (np.linalg.norm(im['deter'][m, L - 1] - post_d, axis=-1) /
         (np.linalg.norm(post_d, axis=-1) + 1e-6)).mean())
    out['L'][str(L)] = row
  res['openloop'] = out


# -------------------------------------------------------------------- main

def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--B', type=int, default=16)
  p.add_argument('--T', type=int, default=1500)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--platform', default='cuda')
  p.add_argument('--reuse', action='store_true')
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run, platform=a.platform)
  path = os.path.join(a.out, f'stage0_{a.env}.npz')
  if a.reuse and os.path.exists(path):
    d = dict(np.load(path))
  else:
    d = collect(wm, a.env, a.B, a.T, a.seed)
    np.savez_compressed(path, **d)
  res = {'env': a.env, 'run': a.run, 'B': a.B, 'T': a.T,
         'episodes': int(d['first'].sum()),
         'score_per_step': float(d['rew'].mean())}
  P = probe(a.env, d, res)
  print(json.dumps(res['probe'], indent=1), flush=True)
  openloop(a.env, wm, d, P, res)
  with open(os.path.join(a.out, f'stage0_{a.env}.json'), 'w') as f:
    json.dump(res, f, indent=1)
  print(json.dumps(res['openloop'], indent=1))


if __name__ == '__main__':
  main()
