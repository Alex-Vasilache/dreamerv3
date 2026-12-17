"""Why is the jump worse than stepping in places (Breakout paddle at 128 steps,
Cartpole pole at 12)? Two suspects, one test each.

A  the loss. Stage 3 trains h with squared error, every feature counting the
   same. Here guess and spread are trained TOGETHER by Gaussian likelihood, so
   unsure features count less. Same network, data, steps and init as stage 3.
   joint    plain likelihood
   joint05  each feature's likelihood times its own sigma (beta-NLL, beta 0.5):
            guards against the known failure where the likelihood gives up on
            hard features instead of learning them
B  the information. Stepping gets the exact actions, the jump only the macro.
   step_blur steps the world model on actions played back from the same macro
   (length drawn from the bin, as the jump does not know it either; continuous
   actions are the rebuilt curve, no noise added).

READING, fixed before the run (95% intervals, resampling test envs):
  loss is a cause  if joint or joint05 / frozen is below 1 (whole interval) at
                   the two places above
  blur is a cause  if step_blur / step is above 1 there, and frozen / step_blur
                   is not above 1
  both may hold. The stage-2/3 mark (error <= 1.05 x stepping for L <= 8) must
  still hold for a joint model to replace the frozen one.
Also: step_avg reads the AVERAGE STATE of 8 rollouts; step_mean averages the 8
readings. If step_avg is worse, averaged states themselves read badly.

  python -m dreamerv3.paper1.stage4b --env E --run RUN --model DIR --out DIR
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
from dreamerv3.paper1 import macro, stage0, stage2, stage4  # noqa: E402

LENGTHS, M = stage2.LENGTHS, stage2.M


class JointJump(stage4.SigmaJump):
  """Guess and spread trained together; sigma reads a detached guess."""

  def __init__(self, beta, *args, seed=0, **kw):
    init = stage2.Jump(*args, seed=seed, **kw).params  # stage 3's own init
    super().__init__(init, *args, seed=seed, **kw)
    self.beta = beta

  def full(self, p, h, z, code):
    _, _, ls = super().full(p, h, z, code)  # mean detached inside
    h2, lg = self.apply(p['mean'], h, z, code)
    return h2, lg, ls

  def losses(self, p, h, z, acts, L, h2, z2):
    jax, jnp = self.jax, self.jnp
    ph, lg, ls = self.full(p, h, z, self.code(acts, L))
    nll = 0.5 * ((h2 - ph) / self.sd * jnp.exp(-ls)) ** 2 + ls
    lh = (nll * jax.lax.stop_gradient(jnp.exp(2 * self.beta * ls))).mean(-1)
    lz = -jnp.take_along_axis(
        jax.nn.log_softmax(lg), z2[..., None].astype(jnp.int32), -1)
    return lh, lz[..., 0].mean(-1)


def blurred_rollouts(wm, env, te, bs, ts, room, K, seed=0):
  """World model stepped on actions played back from the macro. {L: (H, Z)}

  H [K, N, D], Z [K, N, S]: N are the starts with room for L, in order."""
  oh = np.eye(int(te['classes']), dtype=np.float32)
  disc = env in stage2.DISCRETE
  rng, out = np.random.default_rng(seed), {}
  for L in LENGTHS:
    if L <= M:
      continue  # the macro is exact: same as plain stepping
    b, t = bs[room >= L], ts[room >= L]
    hi = macro.bin_of(L, M)[2]
    C = [macro.encode(te['avec'][i, j:j + L], M) for i, j in zip(b, t)]
    H, Z = [], []
    for _ in range(K):
      # actions keep the world model's own format; unused tail stays zero
      A = np.zeros((len(b), hi, *te['action'].shape[2:]), te['action'].dtype)
      n = np.zeros(len(b), int)
      for i, c in enumerate(C):
        s = macro.sample(c, L, rng, disc, kappa=10.0, M=M)
        A[i, :len(s)], n[i] = s, len(s)
      hs, zs = [], []
      for i in range(0, len(b), 64):
        j = np.minimum(np.arange(i, i + 64), len(b) - 1)  # fixed batch
        o = wm.imagine(dict(deter=te['deter'][b[j], t[j]].astype(np.float32),
                            stoch=oh[te['stoch'][b[j], t[j]]]),
                       {'action': A[j]})
        m = min(64, len(b) - i)
        r = np.arange(m)
        hs.append(o['deter'][r, n[j[:m]] - 1].astype(np.float16))
        zs.append(o['stoch'][r, n[j[:m]] - 1].argmax(-1).astype(np.uint8))
      H.append(np.concatenate(hs))
      Z.append(np.concatenate(zs))
    out[L] = np.stack(H), np.stack(Z)
    print(f'  blurred rollouts L={L}', flush=True)
  return out


def evaluate(env, models, te, P, starts, roll, blur, sd):
  bs, ts, room = starts
  SH, SZ = roll
  C = int(te['classes'])
  oh = np.eye(C, dtype=np.float32)
  X = lambda h, z: np.concatenate(
      [np.asarray(h, np.float32), z.reshape(len(z), -1)], -1)
  names = stage0.err_names(env)
  out = {}
  for li, L in enumerate(LENGTHS):
    ok = room >= L
    b, t = bs[ok], ts[ok]
    Y = te['pos'][b, t + L]
    good = ~np.isnan(Y).any(-1)
    h1 = te['deter'][b, t + L].astype(np.float32)
    tt = np.minimum(t[:, None] + np.arange(stage2.LMAX)[None],
                    te['first'].shape[1] - 1)
    acts = te['avec'][b[:, None], tt] * \
        (np.arange(stage2.LMAX) < L)[None, :, None]
    err = lambda p: stage0.errors(env, p[good], Y[good])
    lat = lambda h: (((np.asarray(h, np.float32) - h1) / sd) ** 2).mean(-1)
    e, l = {}, {}
    for k, J in models.items():
      h, lg = J.predict(te['deter'][b, t], te['stoch'][b, t], acts,
                        np.full(len(b), L, np.int32))
      e[k], l[k] = err(P(X(h, stage2.softmax(lg)))), lat(h)
    sets = {'step': (SH[:, ok, li], SZ[:, ok, li])}
    sets['step_blur'] = blur.get(L, sets['step'])
    for k, (h, z) in sets.items():
      rd = np.stack([P(X(a, oh[c])) for a, c in zip(h, z)])
      e[k] = np.mean([err(r) for r in rd], 0)
      e[k + '_mean'] = err(rd.mean(0))
      mh = h.astype(np.float32).mean(0)
      e[k + '_avg'] = err(P(X(mh, np.mean([oh[c] for c in z], 0))))
      l[k], l[k + '_avg'] = np.mean([lat(a) for a in h], 0), lat(mh)
    e['post'] = err(P(X(h1, oh[te['stoch'][b, t + L]])))
    row = dict(n=int(good.sum()),
               probe={k: dict(zip(names, v.mean(0).tolist()))
                      for k, v in e.items()},
               latent={k: float(v.mean()) for k, v in l.items()}, ratio={})
    pairs = [(m, 'step') for m in models] + [('step_blur', 'step')] + \
        [(m, 'step_blur') for m in models] + \
        [(m, 'frozen') for m in models if m != 'frozen'] + \
        [('step_avg', 'step_mean')]
    for x, y in pairs:
      for c, nme in enumerate(names):
        u, v = e[x][:, c], e[y][:, c]
        row['ratio'][f'{nme}: {x}/{y}'] = [
            float(u.mean() / max(v.mean(), 1e-12)),
            *stage2.boot_ratio(u, v, b[good])]
      if y != 'step_mean':
        row['ratio'][f'latent: {x}/{y}'] = [
            float(l[x].mean() / max(l[y].mean(), 1e-12)),
            *stage2.boot_ratio(l[x], l[y], b)]
    out[str(L)] = row
    print(L, json.dumps({k: [round(q, 3) for q in v]
                         for k, v in row['ratio'].items()}), flush=True)
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--model', required=True, help='stage-3 output directory')
  p.add_argument('--stage0', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--chunks', type=int, default=1000)
  p.add_argument('--steps', type=int, default=50000, help='as in stage 3')
  p.add_argument('--starts', type=int, default=2048)
  p.add_argument('--samples', type=int, default=8)
  p.add_argument('--seed', type=int, default=0)
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  name = f'{a.out}/stage4b_{a.env}_s{a.seed}'
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run)
  ld = lambda f: {k: v for k, v in np.load(f).items()}
  te = ld(f'{a.model}/test_{a.env}_32x1500.npz')
  te['avec'] = stage2.action_vec(a.env, te['action'])
  s0 = ld(f'{a.stage0}/stage0_{a.env}.npz')
  ok = ~np.isnan(s0['pos']).any(-1)
  P = stage0.MLP().fit(stage0.feats(s0)[ok], s0['pos'][ok])
  # the same test starts as stages 2 and 3
  room = stage2.room_of(te['first'])
  cand = np.stack(np.nonzero((room >= 1) & ~np.isnan(te['pos']).any(-1)), 1)
  cand = cand[np.random.default_rng(0).permutation(len(cand))[:a.starts]]
  bs, ts = cand.T
  rm = room[bs, ts]
  t0 = time.time()
  roll = stage2.step_rollouts(wm, te, bs, ts, a.samples)
  blur = blurred_rollouts(wm, a.env, te, bs, ts, rm, a.samples)
  print(f'rollouts {time.time() - t0:.0f}s', flush=True)

  with open(f'{a.model}/stage2_{a.env}_macro_s{a.seed}.pkl', 'rb') as f:
    ck = pickle.load(f)
  sd = np.asarray(ck['sd'], np.float32)
  args = ('macro', te['deter'].shape[-1], te['stoch'].shape[-1],
          int(te['classes']), te['avec'].shape[-1], ck['mean'], sd)
  frozen = stage2.Jump(*args, seed=a.seed)
  frozen.params = ck['params']
  res = dict(env=a.env, args=vars(a), hist={}, calibration={})

  def save():
    with open(name + '.json', 'w') as f:
      json.dump(res, f, indent=1)

  res['before'] = evaluate(a.env, dict(frozen=frozen), te, P, (bs, ts, rm),
                           roll, blur, sd)  # test B does not need training
  save()
  tr = ld(f'{a.model}/train_{a.env}_c{a.chunks}.npz')
  tr['avec'] = stage2.action_vec(a.env, tr['action'])
  va = {k: v[:max(1, len(tr['first']) // 20)] for k, v in tr.items()}
  models = dict(frozen=frozen)
  for k, beta in (('joint', 0.0), ('joint05', 0.5)):
    print(f'== {a.env} {k}', flush=True)
    J = JointJump(beta, *args, seed=a.seed)
    res['hist'][k] = J.fit(tr, a.steps, seed=a.seed)
    with open(f'{name}_{k}.pkl', 'wb') as f:
      pickle.dump(J.jax.tree.map(np.asarray, J.params), f)
    res['calibration'][k], _ = stage4.calibration(J, te, va, sd, a.starts)
    # predict() returns the guess only
    M3 = stage2.Jump(*args, seed=a.seed)
    M3.params = J.params['mean']
    models[k] = M3
    save()
  res['L'] = evaluate(a.env, models, te, P, (bs, ts, rm), roll, blur, sd)
  save()
  print('DONE')


if __name__ == '__main__':
  main()
