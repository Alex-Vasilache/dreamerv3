"""Load a trained plain DreamerV3 world model (use_hrl False) for offline use.

  wm = WM(run_dir)            # run_dir holds logdir/config.yaml + ckpt
  carry = wm.init(B)
  carry, act, feat = wm.step(carry, obs)            # filter + own policy
  carry, feat = wm.watch(carry, obs, act)           # filter, actions from outside
  feats = wm.imagine(dyn, acts)                     # open loop, true actions
  deter, stoch = wm.filter(obs, act, dyn0)          # whole replay clips

feat = dict(deter [B, D], stoch [B, S, C]) as float32 numpy.
"""

import os
import pickle
import sys
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def ckpt_file(run, step='latest'):
  if step == 'latest':
    ck = os.path.join(run, 'logdir', 'ckpt')
    if not os.path.isdir(ck):  # jumpy_data_src layout: ckpt/ at top level
      ck = os.path.join(run, 'ckpt')
    return os.path.join(ck, open(os.path.join(ck, 'latest')).read().strip(),
                        'agent.pkl')
  ms = os.path.join(run, 'logdir', 'ckpt_milestones')
  return os.path.join(ms, f'{int(step):012d}', 'agent.pkl')


def config_file(run):
  c = os.path.join(run, 'logdir', 'config.yaml')
  return c if os.path.exists(c) else os.path.join(run, 'config.yaml')


class WM:

  def __init__(self, run, step='latest', platform='cuda'):
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from embodied.jax import internal
    from embodied.jax.agent import Options
    from dreamerv3 import main as dmain
    from dreamerv3.agent import Agent as AgentCls

    self.jax, self.jnp = jax, jnp
    config = elements.Config.load(config_file(run))
    self.config = config
    setup = {k: v for k, v in config.jax.items()
             if k not in Options.__dataclass_fields__}
    setup.update(platform=platform, prealloc=False, transfer_guard=False)
    internal.setup(**setup)

    env = dmain.make_env(config, 0)
    self.obs_space = {k: v for k, v in env.obs_space.items()
                      if not k.startswith('log/')}
    self.act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
    env.close()
    agent_cfg = elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=config.replica, replicas=config.replicas,
        train_ratio=config.run.train_ratio, replay_size=config.replay.size)
    model = object.__new__(AgentCls)
    model.__init__(self.obs_space, self.act_space, agent_cfg)
    assert not model.use_hrl, 'plain DreamerV3 checkpoints only'
    self.model = model
    with open(ckpt_file(run, step), 'rb') as f:
      saved = pickle.load(f)['params']
    self.state = jax.device_put({k: np.asarray(v) for k, v in saved.items()})

    kw = dict(training=False, single=True)
    f32 = jnp.float32
    sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
    ff = lambda feat: dict(deter=f32(feat['deter']), stoch=f32(feat['stoch']))

    def observe(carry, obs):
      enc_c, dyn_c, dec_c, prevact = carry
      reset = obs['is_first']
      enc_c, _, tokens = model.enc(enc_c, obs, reset, **kw)
      dyn_c, _, feat = model.dyn.observe(dyn_c, tokens, prevact, reset, **kw)
      return enc_c, dyn_c, dec_c, feat

    def step(carry, obs):
      enc_c, dyn_c, dec_c, feat = observe(carry, obs)
      act = sample(model.pol(model.feat2tensor(feat), bdims=1))
      return (enc_c, dyn_c, dec_c, act), act, ff(feat)

    def watch(carry, obs, act):
      enc_c, dyn_c, dec_c, feat = observe(carry, obs)
      return (enc_c, dyn_c, dec_c, act), ff(feat)

    def imagine(dyn, acts):
      # dyn: {deter [B, D], stoch [B, S, C]}; acts: {action [B, L, ...]}
      _, feat, _ = model.dyn.imagine(dyn, acts, acts['action'].shape[1],
                                     training=False)
      return ff(feat)

    def filt(obs, act, dyn0):
      # obs, act: [B, T, ...]; act[t] is taken at obs[t]. dyn0: start state.
      B = obs['is_first'].shape[0]
      enc_c, _, _, zero = model.init_policy(B)
      prev = {k: jnp.concatenate([zero[k][:, None], act[k][:, :-1]], 1)
              for k in act}
      reset = obs['is_first']
      _, _, tokens = model.enc(enc_c, obs, reset, training=False)
      _, _, feat = model.dyn.observe(dyn0, tokens, prev, reset, training=False)
      return feat['deter'].astype(jnp.float16), \
          feat['stoch'].argmax(-1).astype(jnp.uint8)

    def decode(deter, stoch):
      # deter [B, D], stoch [B, S, C] (one-hot or probabilities) -> images 0..1
      B = deter.shape[0]
      dec_c = model.init_policy(B)[2]
      _, _, rec = model.dec(dec_c, dict(deter=deter, stoch=stoch),
                            jnp.zeros(B, bool), training=False, single=True)
      return {k: f32(v.pred()) for k, v in rec.items()
              if len(self.obs_space[k].shape) == 3}

    def dec_mse(deter, stoch, target, key):
      # mean squared pixel error of the decoder on one image key (0..1)
      B = deter.shape[0]
      dec_c = model.init_policy(B)[2]
      _, _, rec = model.dec(dec_c, dict(deter=deter, stoch=stoch),
                            jnp.zeros(B, bool), training=False, single=True)
      return ((f32(rec[key].pred()) - target) ** 2).mean()

    def init(dummy):
      return model.init_policy(self.B)

    def jitp(fn):
      p = nj.pure(fn)
      return jax.jit(lambda st, seed, *a: p(st, *a, seed=seed)[1])

    self._step, self._watch = jitp(step), jitp(watch)
    self._imagine, self._initf = jitp(imagine), init
    self._filter = jitp(filt)
    self._decode = jitp(decode)
    self._dec_mse = nj.pure(dec_mse)
    self._init = {}
    self.seed = 0

  def _seed(self):
    self.seed += 1
    return self.jnp.array([self.seed, 0], self.jnp.uint32)

  def init(self, B):
    if B not in self._init:
      import ninjax as nj
      self.B = B
      p = nj.pure(self._initf)
      self._init[B] = self.jax.jit(lambda st, seed: p(st, 0, seed=seed)[1])
    return self._init[B](self.state, self._seed())

  def _obs(self, obs):
    return {k: self.jnp.asarray(obs[k]) for k in self.obs_space}

  def step(self, carry, obs):
    carry, act, feat = self._step(self.state, self._seed(), carry,
                                  self._obs(obs))
    return carry, {k: np.asarray(v) for k, v in act.items()}, \
        {k: np.asarray(v) for k, v in feat.items()}

  def watch(self, carry, obs, act):
    act = {k: self.jnp.asarray(v) for k, v in act.items()}
    carry, feat = self._watch(self.state, self._seed(), carry,
                              self._obs(obs), act)
    return carry, {k: np.asarray(v) for k, v in feat.items()}

  def imagine(self, dyn, acts):
    dyn = {k: self.jnp.asarray(v) for k, v in dyn.items()}
    acts = {k: self.jnp.asarray(v) for k, v in acts.items()}
    out = self._imagine(self.state, self._seed(), dyn, acts)
    return {k: np.asarray(v) for k, v in out.items()}

  def filter(self, obs, act, dyn0):
    """Posterior states for replay clips: deter [B,T,D] f16, stoch [B,T,S] u8."""
    act = {k: self.jnp.asarray(v) for k, v in act.items()}
    dyn0 = {k: self.jnp.asarray(v) for k, v in dyn0.items()}
    d, s = self._filter(self.state, self._seed(), self._obs(obs), act, dyn0)
    return np.asarray(d), np.asarray(s)

  def decode(self, deter, stoch, batch=256):
    """States -> decoded images {key: [N, H, W, C] in 0..1}."""
    out = []
    for i in range(0, len(deter), batch):
      h, z = deter[i:i + batch], stoch[i:i + batch]
      pad = batch - len(h)  # fixed batch: one compile
      h = np.pad(h, ((0, pad), (0, 0)), 'edge').astype(np.float32)
      z = np.pad(z, ((0, pad), (0, 0), (0, 0)), 'edge').astype(np.float32)
      o = self._decode(self.state, self._seed(), self.jnp.asarray(h),
                       self.jnp.asarray(z))
      out.append({k: np.asarray(v)[:batch - pad] for k, v in o.items()})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}

  def finetune_decoder(self, sample, key, steps, lr=1e-4, log=1000, val=None):
    """Fine-tune ONLY the decoder (display use) on (deter, stoch, image) batches.

    sample(i) -> (deter [B, D], stoch [B, S, C] probs, image [B, H, W, 3] 0..1).
    val() -> same, scored every `log` steps. Returns the loss history."""
    import time
    jax, jnp = self.jax, self.jnp
    dp = {k: v for k, v in self.state.items() if k.startswith('dec/')}
    rest = {k: v for k, v in self.state.items() if not k.startswith('dec/')}
    p = self._dec_mse
    f = lambda dp, seed, h, z, x: p({**rest, **dp}, h, z, x, key, seed=seed)[1]
    vg = jax.jit(jax.value_and_grad(f))
    ev = jax.jit(f)
    m = jax.tree.map(jnp.zeros_like, dp)
    v = jax.tree.map(jnp.zeros_like, dp)

    @jax.jit
    def adam(dp, m, v, g, i):
      m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
      v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
      c1, c2 = 1 - 0.9 ** i, 1 - 0.999 ** i
      dp = jax.tree.map(lambda w, a, b: w - lr * (a / c1) / (
          jnp.sqrt(b / c2) + 1e-8), dp, m, v)
      return dp, m, v

    hist, t0 = [], time.time()
    best, bdp = np.inf, dp
    if val is not None:  # the untouched decoder is a candidate too
      best = float(np.mean([float(ev(dp, self._seed(), *(
          jnp.asarray(a, jnp.float32) for a in b))) for b in val()]))
      hist.append(dict(step=0, val=best))
      print('  decoder', hist[-1], flush=True)
    for i in range(1, steps + 1):
      h, z, x = (jnp.asarray(a, jnp.float32) for a in sample(i))
      loss, g = vg(dp, self._seed(), h, z, x)
      dp, m, v = adam(dp, m, v, g, i)
      if i % log == 0 or i == steps:
        row = dict(step=i, train=float(loss))
        if val is not None:
          row['val'] = float(np.mean([float(ev(dp, self._seed(), *(
              jnp.asarray(a, jnp.float32) for a in b))) for b in val()]))
        if row.get('val', -1) < best:
          best, bdp = row['val'], dp
        hist.append(row)
        print('  decoder', row, f'{time.time() - t0:.0f}s', flush=True)
    if val is not None:  # keep the step with the best held-out score
      dp = bdp
      print('  decoder kept val', best, flush=True)
    self.state = {**self.state, **dp}
    return hist
