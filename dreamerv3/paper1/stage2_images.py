"""Decode jump and step-by-step predictions to images, next to the real frames.

Fresh episodes of the trained policy (seed 2, frames kept), saved jump models,
the world model's own decoder. Saves
  images_ENV.npz   example rows for the figure. Which examples: fixed rule, not
                   picked by eye: A starts 10 steps into an episode, B and C are
                   random starts (all with 128 steps left in the episode)
  images_ENV.json  image error per length over many starts, on all pixels and
                   on moving pixels only (those where the real end frame differs
                   from the start frame by more than 0.1, same mask for all)

  python -m dreamerv3.paper1.stage2_images --env E --run RUN --model DIR --out DIR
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
from dreamerv3.paper1 import stage0, stage2  # noqa: E402


def collect(wm, B, T, seed):
  from dreamerv3 import main as dmain
  envs = [dmain.make_env(wm.config, 1000 + seed * 100 + i) for i in range(B)]
  keys = [k for k, v in wm.obs_space.items() if len(v.shape) == 3]
  key = 'image' if 'image' in keys else keys[0]  # ant: overhead camera
  carry = wm.init(B)
  obs = [e.step({'action': e.act_space['action'].sample(), 'reset': True})
         for e in envs]
  rec = {k: [] for k in ('deter', 'stoch', 'action', 'first', 'image')}
  for t in range(T):
    ob = {k: np.stack([o[k] for o in obs]) for k in wm.obs_space}
    carry, act, feat = wm.step(carry, ob)
    rec['deter'].append(feat['deter'].astype(np.float16))
    rec['stoch'].append(feat['stoch'].argmax(-1).astype(np.uint8))
    rec['action'].append(act['action'])
    rec['first'].append(ob['is_first'])
    rec['image'].append(ob[key])
    obs = [e.step({'action': act['action'][i], 'reset': bool(o['is_last'])})
           for i, (e, o) in enumerate(zip(envs, obs))]
  for e in envs:
    e.close()
  out = {k: np.stack(v, 1) for k, v in rec.items()}
  out['classes'] = np.array(feat['stoch'].shape[-1])
  return out, key


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--env', required=True)
  p.add_argument('--run', required=True)
  p.add_argument('--model', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--B', type=int, default=16)
  p.add_argument('--T', type=int, default=700)
  p.add_argument('--starts', type=int, default=768)
  p.add_argument('--samples', type=int, default=8)
  a = p.parse_args()
  os.makedirs(a.out, exist_ok=True)
  from dreamerv3.paper1.wm import WM
  wm = WM(a.run)
  d, key = collect(wm, a.B, a.T, seed=2)
  d['avec'] = stage2.action_vec(a.env, d['action'])
  C = int(d['classes'])
  oh = np.eye(C, dtype=np.float32)
  with open(f'{a.model}/stage2_{a.env}_macro_s0.pkl', 'rb') as f:
    ck = pickle.load(f)
  J = stage2.Jump('macro', d['deter'].shape[-1], d['stoch'].shape[-1], C,
                  d['avec'].shape[-1], ck['mean'], ck['sd'])
  J.params = ck['params']

  room = stage2.room_of(d['first'])
  age = np.zeros_like(room)  # steps since the episode began
  for t in range(1, a.T):
    age[:, t] = np.where(d['first'][:, t], 0, age[:, t - 1] + 1)
  rng = np.random.default_rng(0)
  early = np.argwhere((room >= 128) & (age == 10))
  anyt = np.argwhere(room >= 128)
  print('starts with 128 steps left: early', len(early), 'all', len(anyt))
  ex = np.concatenate([early[:1], anyt[rng.permutation(len(anyt))[:2]]])
  cand = np.argwhere(room >= 1)
  cand = cand[rng.permutation(len(cand))[:a.starts]]
  starts = np.concatenate([ex, cand])
  bs, ts = starts[:, 0], starts[:, 1]
  rm = room[bs, ts]
  SH, SZ = stage2.step_rollouts(wm, d, bs, ts, a.samples)

  img = lambda h, z: wm.decode(np.asarray(h, np.float32), z)[key]
  real = lambda b, t: d['image'][b, t].astype(np.float32) / 255
  n = len(ex)
  tiles = {k: [] for k in ('real', 'post', 'step', 'jump')}
  res = {}
  for li, L in enumerate(stage2.LENGTHS):
    ok = rm >= L
    b, t = bs[ok], ts[ok]
    tt = np.minimum(t[:, None] + np.arange(J.maxL)[None], a.T - 1)
    acts = d['avec'][b[:, None], tt] * \
        (np.arange(J.maxL) < L)[None, :, None]
    jh, jl = J.predict(d['deter'][b, t], d['stoch'][b, t], acts,
                       np.full(len(b), L, np.int32))
    jump = img(jh, stage2.softmax(jl))
    steps = np.stack([img(SH[k][ok, li], oh[SZ[k][ok, li]])
                      for k in range(a.samples)])
    post = img(d['deter'][b, t + L], oh[d['stoch'][b, t + L]])
    X, X0 = real(b, t + L), real(b, t)
    mask = (np.abs(X - X0).max(-1, keepdims=True) > 0.1)
    mask = np.broadcast_to(mask, X.shape)
    e2 = dict(jump=(jump - X) ** 2, step_mean=(steps.mean(0) - X) ** 2,
              post=(post - X) ** 2, stay=(X0 - X) ** 2,
              step=((steps - X[None]) ** 2).mean(0))
    res[str(L)] = dict(
        n=int(ok.sum()), moving_share=float(mask.mean()),
        all={k: float(v.mean()) for k, v in e2.items()},
        moving={k: float(v[mask].mean()) for k, v in e2.items()})
    # the examples are the first n starts and have room for every length
    for k, v in (('real', X), ('post', post), ('step', steps[0]),
                 ('jump', jump)):
      tiles[k].append((np.clip(v[:n], 0, 1) * 255).astype(np.uint8))
    print(L, res[str(L)], flush=True)
  np.savez_compressed(
      f'{a.out}/images_{a.env}.npz', start=(real(bs[:n], ts[:n]) * 255)
      .astype(np.uint8), lengths=np.array(stage2.LENGTHS), age=age[bs, ts][:n],
      **{k: np.stack(v, 1) for k, v in tiles.items()})
  with open(f'{a.out}/images_{a.env}.json', 'w') as f:
    json.dump(dict(env=a.env, model=a.model, L=res), f, indent=1)


if __name__ == '__main__':
  main()
