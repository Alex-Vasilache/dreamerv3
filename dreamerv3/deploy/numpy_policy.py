"""The DreamerV3 policy step in pure numpy, for running on the robot phone.

This is a port of the policy half of `dreamerv3/agent.py` -- encoder, RSSM
observe, actor head -- with no JAX, no ninjax and no repo imports. It is meant
to be copied verbatim into the phone app (Chaquopy already runs Python there),
so it must stay importable with nothing but numpy.

Why a port rather than a converter: TFLite/LiteRT bakes weights into the model
file at conversion time, so every weight update from the learner would mean
reconverting and shipping a new model. Here the weights are a plain .npz that
`load` swaps in place, which is exactly the update path the bridge already has.

The scope is deliberately the *acting* path only. There is no imagination, no
decoder, no value head -- the learner keeps all of that.

HRL (Director) agents: when the manifest carries meta['hrl'] the same class
runs `Agent.policy`'s hierarchical branch instead of the flat actor: the
manager re-decides a goal code when its hold runs out (or, with the reach
test, when the held goal is reached), the code is decoded to a goal deter,
and the worker head acts on (deter, stoch, goal[, countdown]). The carry then
also holds the decoded goal, the code and the countdown (`goal`, `skill`,
`countdown`); `last_switch` says whether the manager decided this step.
Checked by `tools/robot/dev/test_numpy_hrl_policy.py`.

`tools/robot/dev/export_policy.py` writes the .npz this reads, and
`tools/robot/dev/test_numpy_policy.py` checks the output against the JAX
agent step for step. Any edit here must keep that test passing: a silent divergence between
this and the learner's own policy would show up only as a robot that acts
subtly worse than its training curve claims.
"""

import io
import json

import numpy as np

__all__ = ['NumpyPolicy']

F32 = np.float32
# Must match export.SCALE_SUFFIX, DELTA_INT8 and DELTA_XOR; this file cannot
# import them (see above).
SCALE_SUFFIX = '.scale'
DELTA_INT8 = '@d'
DELTA_XOR = '@x'


def read_npz(source):
  """Every array of an .npz, from a path or from its bytes."""
  if isinstance(source, (bytes, bytearray)):
    source = io.BytesIO(source)
  with np.load(source, allow_pickle=False) as data:
    return {k: data[k] for k in data.files}


def is_delta(blob):
  """Whether pushed npz bytes are a delta (export.encode with a base)."""
  with np.load(io.BytesIO(blob), allow_pickle=False) as data:
    return '__base__' in data.files


def expand_delta(blob, base_path):
  """The full npz bytes a delta stands for, rebuilt from the push it names
  as its base, which must be the one stored at `base_path`."""
  delta = read_npz(blob)
  base = read_npz(base_path)
  want = str(delta['__base__'])
  have = str(base['__stamp__']) if '__stamp__' in base else None
  if want != have:
    raise ValueError('delta built on %s, but %s holds %s'
                     % (want, base_path, have))
  out = {}
  for k, v in delta.items():
    if k == '__base__':
      continue
    if k.endswith(DELTA_INT8):
      name = k[:-len(DELTA_INT8)]
      out[name] = (base[name].view(np.uint8) + v).view(np.int8)
    elif k.endswith(DELTA_XOR):
      name = k[:-len(DELTA_XOR)]
      out[name] = (base[name].view(np.uint16) ^ v).view(np.float16)
    else:
      out[k] = v
  buffer = io.BytesIO()
  np.savez(buffer, **out)
  return buffer.getvalue()


# --- primitives, matching embodied/jax/nets.py -----------------------------


def silu(x):
  # jax.nn.silu. Computed in float32; the exp is the only place a float16
  # port would lose accuracy, and we do not have one.
  return x / (1.0 + np.exp(-x, dtype=F32))


def sigmoid(x):
  return 1.0 / (1.0 + np.exp(-x, dtype=F32))


def relu(x):
  return np.maximum(x, 0.0)


ACTS = {'silu': silu, 'relu': relu}


def cosine_max(goal, feat):
  """hrl/tensors.goal_reward_cosine_max: the worker's goal match."""
  gnorm = np.linalg.norm(goal) + 1e-12
  fnorm = np.linalg.norm(feat) + 1e-12
  norm = max(gnorm, fnorm)
  return float(np.sum((goal / norm) * (feat / norm)))


def twohot_bins(n):
  """heads.symexp_twohot's bins (odd n: symmetric around an exact 0)."""
  if n % 2 == 1:
    half = np.linspace(-20, 0, (n - 1) // 2 + 1, dtype=F32)
    half = np.sign(half) * (np.exp(np.abs(half)) - 1)
    return np.concatenate([half, -half[:-1][::-1]], 0).astype(F32)
  half = np.linspace(-20, 0, n // 2, dtype=F32)
  half = np.sign(half) * (np.exp(np.abs(half)) - 1)
  return np.concatenate([half, -half[::-1]], 0).astype(F32)


def twohot_pred(logits, bins):
  """outs.TwoHot.pred, with its symmetric sum (exactly 0 for uniform probs)."""
  p = softmax(np.asarray(logits, F32), -1)
  n = len(bins)
  if n % 2 == 1:
    m = (n - 1) // 2
    return float((p[m] * bins[m]) + ((p[:m] * bins[:m])[::-1]
                                     + p[m + 1:] * bins[m + 1:]).sum())
  h = n // 2
  return float(((p[:h] * bins[:h])[::-1] + p[h:] * bins[h:]).sum())


def symlog(x):
  return np.sign(x) * np.log1p(np.abs(x))


def rms_norm(x, scale, eps=1e-4):
  """nets.Norm(impl='rms'). Always in float32, as the JAX version is."""
  x = x.astype(F32)
  mean2 = np.mean(np.square(x), axis=-1, keepdims=True)
  return x * (scale / np.sqrt(mean2 + eps))


def linear(x, kernel, bias=None):
  y = x @ kernel
  return y if bias is None else y + bias


def block_linear(x, kernel, bias, blocks):
  """nets.BlockLinear: a grouped matmul, einsum '...ki,kio->...ko'.

  Written as a batched matmul rather than einsum on purpose. einsum picks a
  generic loop path for this contraction, which on the phone's numpy is not
  BLAS-backed; `matmul` on a (blocks, 1, in) x (blocks, in, out) pair dispatches
  to a batched gemm instead. Same arithmetic, and it is the single hottest
  operation in the policy -- dynhid0 alone is 425k multiply-accumulates.
  """
  insize = x.shape[-1]
  x = x.reshape(*x.shape[:-1], blocks, insize // blocks)
  y = np.matmul(x[..., :, None, :], kernel)[..., :, 0, :]
  y = y.reshape(*y.shape[:-2], -1)
  return y + bias


def softmax(x, axis=-1):
  x = x - x.max(axis=axis, keepdims=True)
  e = np.exp(x)
  return e / e.sum(axis=axis, keepdims=True)


class NumpyPolicy:
  """One acting step of the agent, carrying its own RSSM state.

  Usage on the phone:

      pol = NumpyPolicy('policy.npz')
      carry = pol.initial()
      # then, once per control tick:
      act, carry = pol.step({'orientation': ..., 'wheels': ...}, carry,
                            is_first=False)
  """

  def __init__(self, path=None, seed=0):
    self.rng = np.random.default_rng(seed)
    self.w = {}
    self.meta = {}
    self.nonfinite = 0  # actions refused by the finite check in _actor
    self.explore = 1.0  # scale on the sampled action's spread ('train' mode)
    self.last_switch = False  # HRL: the manager decided a new goal this step
    if path is not None:
      self.load(path)

  # -- weights ------------------------------------------------------------

  def load(self, path):
    """Swap in a new weight set. Safe to call between steps; the RSSM carry
    stays valid because only the parameters change, not the state layout."""
    with np.load(path, allow_pickle=False) as data:
      meta = json.loads(str(data['__meta__'].item()))
      w = {}
      for k in data.files:
        if k.startswith('__') or k.endswith(SCALE_SUFFIX):
          continue
        v = np.asarray(data[k], F32)
        if k + SCALE_SUFFIX in data.files:
          # int8 codes with one scale per output channel (export.py,
          # weights_dtype int8); dequantized once here, not per step.
          v = v * np.asarray(data[k + SCALE_SUFFIX], F32)
        w[k] = v
    if self.meta and meta['signature'] != self.meta['signature']:
      raise ValueError(
          'Refusing to load weights with a different architecture: '
          f"{meta['signature']} != {self.meta['signature']}")
    self.meta, self.w = meta, w
    return meta

  # -- state --------------------------------------------------------------

  @property
  def hrl(self):
    return self.meta.get('hrl')

  def initial(self):
    m = self.meta
    carry = dict(
        deter=np.zeros(m['deter'], F32),
        stoch=np.zeros((m['stoch'], m['classes']), F32),
        prevact=np.zeros(m['act_dim'], F32))
    h = m.get('hrl')
    if h:
      # Agent.init_policy's manager carry: the decoded goal held by the
      # worker, the manager's code, and mgr_step (steps left on the goal
      # with variable holds, steps since the decision with a fixed K). 0
      # makes the first step decide, as a reset does.
      carry.update(
          goal=np.zeros(m['deter'], F32),
          skill=np.zeros(tuple(h['skill_shape']), F32),
          countdown=0)
    return carry

  # -- the step -----------------------------------------------------------

  def step(self, obs, carry, is_first=False, mode='train'):
    """Return (action, carry). `obs` maps each vector key to its raw array.

    `mode='train'` samples, matching what the actor does while collecting;
    `mode='eval'` takes the distribution mode, which is what you want for a
    demo run where exploration noise is not wanted.
    """
    return self.finish(obs, carry, self.precompute(carry, is_first), mode,
                       is_first=is_first)

  def precompute(self, carry, is_first=False):
    """The half of the step that does not need the observation.

    The GRU advances the deterministic state from the previous carry and the
    previous action alone, and it is about half the arithmetic and half the
    weights streamed (dynhid0 is the largest kernel in the policy). On the
    robot the observation arrives at a known moment and the action is due a
    few milliseconds later, so this runs *before* it arrives, right after the
    previous step while the core is still warm, and only `finish` is on the
    sensor-to-torque path.
    """
    deter, stoch, prevact = carry['deter'], carry['stoch'], carry['prevact']
    if is_first:
      # nn.mask(..., ~reset): the carry and the previous action are zeroed on
      # the first step of an episode rather than carried across the boundary.
      deter = np.zeros_like(deter)
      stoch = np.zeros_like(stoch)
      prevact = np.zeros_like(prevact)
    return self._core(deter, stoch, prevact)

  def finish(self, obs, carry, deter, mode='train', is_first=False):
    """The observation-dependent half: encode, posterior, actor.

    `deter` is what `precompute` returned for this same `carry`. `is_first`
    matters only to an HRL policy (a reset forces a manager decision); a
    carry fresh from `initial()` already decides on its first step.
    """
    tokens = self._encode(obs)
    stoch, logit = self._obs_stoch(deter, tokens)
    self.last_post = (deter, stoch, logit)   # for deploy/emotion.py
    if self.hrl:
      goal, skill, countdown, extra = self._manager_step(
          deter, stoch, carry, is_first, mode)
      act = self._actor(deter, stoch, mode, extra)
      carry = dict(deter=deter, stoch=stoch, prevact=act, goal=goal,
                   skill=skill, countdown=countdown)
      return act, carry
    act = self._actor(deter, stoch, mode)
    carry = dict(deter=deter, stoch=stoch, prevact=act)
    return act, carry

  # -- pieces -------------------------------------------------------------

  def _encode(self, obs):
    w, m = self.w, self.meta
    # DictConcat sorts its keys, so the encoder input order is the sorted
    # observation key order, not the order the caller happens to use.
    parts = [np.asarray(obs[k], F32).reshape(-1) for k in m['obs_keys']]
    x = np.concatenate(parts, -1)
    if m['symlog']:
      x = symlog(x)
    for i in range(m['enc_layers']):
      x = linear(x, w[f'enc/mlp{i}/kernel'], w[f'enc/mlp{i}/bias'])
      x = silu(rms_norm(x, w[f'enc/mlp{i}norm/scale']))
    if m.get('cnn'):
      # Camera (meta['cnn'], export.py): the image tokens follow the MLP's,
      # as rssm.Encoder concatenates them. numpy_vision.py, docs/robot/CAMERA.md.
      x = np.concatenate([x, self.image_tokens(obs)], -1)
    return x

  def image_tokens(self, obs):
    """The conv encoder's tokens for obs['eye'] (cached per image object)."""
    enc = getattr(self, '_conv', None)
    if enc is None or enc.w is not self.w:
      try:
        from numpy_vision import ConvEncoder   # flat layout on the phone
      except ImportError:
        from dreamerv3.deploy.numpy_vision import ConvEncoder
      enc = self._conv = ConvEncoder(self.w, self.meta['cnn'])
    return enc(obs)

  def _core(self, deter, stoch, action):
    """RSSM._core: the blocked GRU that advances the deterministic state."""
    w, m = self.w, self.meta
    g = m['blocks']
    stoch = stoch.reshape(-1)
    # action /= max(1, |action|), elementwise -- keeps an out-of-range action
    # from blowing up the recurrence.
    action = action / np.maximum(1.0, np.abs(action))

    x0 = linear(deter, w['dyn/dynin0/kernel'], w['dyn/dynin0/bias'])
    x0 = silu(rms_norm(x0, w['dyn/dynin0norm/scale']))
    x1 = linear(stoch, w['dyn/dynin1/kernel'], w['dyn/dynin1/bias'])
    x1 = silu(rms_norm(x1, w['dyn/dynin1norm/scale']))
    x2 = linear(action, w['dyn/dynin2/kernel'], w['dyn/dynin2/bias'])
    x2 = silu(rms_norm(x2, w['dyn/dynin2norm/scale']))

    x = np.concatenate([x0, x1, x2], -1)          # (3*hidden,)
    x = np.repeat(x[None, :], g, axis=0)           # (g, 3*hidden)
    x = np.concatenate([deter.reshape(g, -1), x], -1).reshape(-1)

    for i in range(m['dynlayers']):
      x = block_linear(
          x, w[f'dyn/dynhid{i}/kernel'], w[f'dyn/dynhid{i}/bias'], g)
      x = silu(rms_norm(x, w[f'dyn/dynhid{i}norm/scale']))

    x = block_linear(x, w['dyn/dyngru/kernel'], w['dyn/dyngru/bias'], g)
    # Gates are split within each block, then flattened back.
    gates = x.reshape(g, -1)
    reset, cand, update = np.split(gates, 3, axis=-1)
    reset = reset.reshape(-1)
    cand = cand.reshape(-1)
    update = update.reshape(-1)
    reset = sigmoid(reset)
    cand = np.tanh(reset * cand)
    # The -1 bias makes the gate start closed, so the state persists by
    # default rather than being overwritten each step.
    update = sigmoid(update - 1.0)
    return update * cand + (1 - update) * deter

  def _obs_stoch(self, deter, tokens):
    """Posterior over the stochastic state given the new observation."""
    w, m = self.w, self.meta
    x = np.concatenate([deter, tokens], -1)
    for i in range(m['obslayers']):
      x = linear(x, w[f'dyn/obs{i}/kernel'], w[f'dyn/obs{i}/bias'])
      x = silu(rms_norm(x, w[f'dyn/obs{i}norm/scale']))
    logit = linear(x, w['dyn/obslogit/kernel'], w['dyn/obslogit/bias'])
    logit = logit.reshape(m['stoch'], m['classes'])
    return self._sample_onehot(logit), logit

  def _sample_onehot(self, logit):
    unimix = self.meta['unimix']
    probs = softmax(logit.astype(F32), -1)
    if unimix:
      probs = (1 - unimix) * probs + unimix / probs.shape[-1]
    # Per-row categorical draw, vectorised: one uniform per row against the
    # row's cumulative distribution.
    cdf = np.cumsum(probs, -1)
    u = self.rng.random((probs.shape[0], 1), dtype=np.float64)
    idx = (u > cdf).sum(-1)
    idx = np.minimum(idx, probs.shape[-1] - 1)
    out = np.zeros_like(probs)
    out[np.arange(probs.shape[0]), idx] = 1.0
    return out.astype(F32)

  def _actor(self, deter, stoch, mode, extra=None):
    """The (worker) actor. `extra`: the HRL worker's goal inputs appended to
    the features, as Agent._feat_goal2tensor does; None for the flat actor
    (and for an HRL policy, zeros of the goal width, for benchmarking)."""
    w, m = self.w, self.meta
    parts = [deter, stoch.reshape(-1)]
    if extra is None and m.get('hrl'):
      extra = [np.zeros(self._goal_width(), F32)]
    if extra is not None:
      parts += [np.asarray(e, F32).reshape(-1) for e in extra]
    x = np.concatenate(parts, -1)
    for i in range(m['pol_layers']):
      x = linear(x, w[f'pol/mlp/linear{i}/kernel'], w[f'pol/mlp/linear{i}/bias'])
      x = silu(rms_norm(x, w[f'pol/mlp/norm{i}/scale']))
    # One head per action key, concatenated in sorted key order as
    # DictConcat feeds them back to the RSSM: ['drive'], or ['drive',
    # 'gaze'] with the camera's gaze action (meta['act_keys']).
    keys = m.get('act_keys') or [m['act_key']]
    mean = np.concatenate([linear(
        x, w[f'pol/head/{k}/mean/kernel'], w[f'pol/head/{k}/mean/bias'])
        for k in keys], -1)
    raw = np.concatenate([linear(
        x, w[f'pol/head/{k}/stddev/kernel'], w[f'pol/head/{k}/stddev/bias'])
        for k in keys], -1)
    lo, hi = m['minstd'], m['maxstd']
    stddev = (hi - lo) * sigmoid(raw + 2.0) + lo
    mean = np.tanh(mean)
    self.last_dist = (mean, stddev)
    if mode == 'eval':
      act = mean
    else:
      act = self._sample_action(mean, stddev)
    # A non-finite action would go straight to the wheels as a garbage PWM
    # value, so it is worth the two microseconds to refuse it. This has never
    # fired in testing; it is here because the failure it prevents is physical.
    # (Note: numpy on macOS/Accelerate raises spurious divide-by-zero and
    # overflow flags on perfectly finite matmuls, so trust this check rather
    # than np.seterr warnings when debugging on the Mac.)
    if not np.isfinite(act).all():
      self.nonfinite += 1
      return np.zeros_like(act)
    # The env clips before it reaches the wheels; do it here so the action the
    # phone stores in replay is the action it actually applied.
    return np.clip(act, -1.0, 1.0).astype(F32)

  def _sample_action(self, mean, stddev):
    # explore: a scale on the policy's own spread, set from outside
    # (PolicyRunner's affect: arousal widens it, pain narrows it).
    return mean + self.explore * stddev * self.rng.standard_normal(
        mean.shape).astype(F32)

  # -- HRL: manager, goal decoder, reach test -------------------------------
  #
  # A port of Agent.policy's use_hrl branch (dreamerv3/agent.py) and of
  # ManagerMixin._manager_skill_step / GoalCodeMixin (dreamerv3/hrl/). Only
  # the acting path: no critics except the worker critic the 'done' reach
  # test asks, no training state. Mode 'train' samples the manager's code as
  # the JAX policy does; 'eval' takes its mode (like agent.eval_greedy).

  def _mlp(self, prefix, x, layers, norm=True, act='silu'):
    """nets.MLP / hrl.lipschitz.LipMLP (lip off): Linear -> [rms] -> act."""
    w, f = self.w, ACTS[act]
    for i in range(layers):
      x = linear(x, w[f'{prefix}/linear{i}/kernel'], w[f'{prefix}/linear{i}/bias'])
      if norm:
        x = rms_norm(x, w[f'{prefix}/norm{i}/scale'])
      x = f(x)
    return x

  def _goal_width(self):
    h = self.hrl
    return self.meta['deter'] + (1 if h['timed'] else 0)

  def _manager_logits(self, deter, stoch):
    """The manager head's outputs at this state: {'skill': (L, C) logits
    after unimix (log-probabilities), 'duration': (n,) logits or absent}."""
    h, w = self.hrl, self.w
    x = np.concatenate([deter, stoch.reshape(-1)], -1)
    x = self._mlp('manager_pol/mlp', x, h['mgr_layers'], True, h['mgr_act'])
    head = 'manager_pol/head/skill' if h['mgr_dict'] else 'manager_pol/head'
    logit = linear(x, w[f'{head}/logits/kernel'], w[f'{head}/logits/bias'])
    logit = logit.reshape(tuple(h['skill_shape']))
    probs = softmax(logit.astype(F32), -1)
    if h['mgr_unimix']:
      probs = (1 - h['mgr_unimix']) * probs + h['mgr_unimix'] / probs.shape[-1]
    out = {'skill': np.log(probs)}
    key = 'manager_pol/head/duration/logits/kernel'
    if h['variable'] and not h['dur_fixed'] and key in w:
      out['duration'] = linear(
          x, w[key], w['manager_pol/head/duration/logits/bias'])
    return out

  def _sample_skill(self, logits, mode):
    """One-hot code (L, C) from per-block logits: a draw, or the argmax."""
    if mode == 'eval':
      idx = np.argmax(logits, -1)
    else:
      cdf = np.cumsum(softmax(logits, -1), -1)
      u = self.rng.random((logits.shape[0], 1), dtype=np.float64)
      idx = np.minimum((u > cdf).sum(-1), logits.shape[-1] - 1)
    out = np.zeros(logits.shape, F32)
    out[np.arange(logits.shape[0]), idx] = 1.0
    return out

  def _sample_duration(self, logits, mode):
    if mode == 'eval':
      return int(np.argmax(logits))
    cdf = np.cumsum(softmax(np.asarray(logits, F32), -1))
    return int(min((self.rng.random() > cdf).sum(), len(cdf) - 1))

  def _decode_goal(self, skill):
    """The goal decoder: code (L, C) -> goal deter (D,)."""
    h, w = self.hrl, self.w
    g = h['goal_dec']
    if g['kind'] == 'vq':
      # GoalVQDecoder: codebook lookup, flatten, LipMLP trunk, out layer.
      x = np.einsum('lc,lcd->ld', skill, w['goal_dec/codebook/table'])
      x = self._mlp('goal_dec/mlp', x.reshape(-1), g['layers'],
                    g['norm'] == 'rms', g['act'])
      return linear(x, w['goal_dec/out/kernel'], w['goal_dec/out/bias'])
    # Director: an MLPHead on the flattened one-hot, 'mse' output.
    x = self._mlp('goal_dec/mlp', skill.reshape(-1), g['layers'],
                  g['norm'] == 'rms', g['act'])
    return linear(x, w['goal_dec/head/pred/kernel'], w['goal_dec/head/pred/bias'])

  def _worker_value(self, deter, stoch, goal):
    """wkr_goal_val's prediction for (state, goal), countdown input 0.

    Note the two-hot mean is ill-conditioned while the critic is young: its
    outer bins reach +-4.8e8 and cancel in mirrored pairs, so float32
    rounding of the logits alone moves it by up to ~0.1-0.5 (the JAX critic
    has the same noise). The logits themselves match the JAX head to ~1e-6.
    """
    logits = self._worker_value_logits(deter, stoch, goal)
    if not hasattr(self, '_bins') or len(self._bins) != logits.shape[-1]:
      self._bins = twohot_bins(logits.shape[-1])
    return twohot_pred(logits, self._bins)

  def _worker_value_logits(self, deter, stoch, goal):
    h, w = self.hrl, self.w
    parts = [deter, stoch.reshape(-1), goal]
    if h['timed']:
      parts.append(np.zeros(1, F32))
    x = self._mlp('wkr_goal_val/mlp', np.concatenate(parts, -1),
                  h['val_layers'], True, h['val_act'])
    return linear(x, w['wkr_goal_val/head/logits/kernel'],
                  w['wkr_goal_val/head/logits/bias'])

  def _reached(self, goal, deter, stoch):
    """GoalCodeMixin._goal_reached for the held (decoded) goal."""
    h, w = self.hrl, self.w
    cos = cosine_max(goal, deter)
    mode = h['reach_mode']
    if mode == 'mse':
      err = float(np.mean(np.square(goal - deter)))
      return err <= h['reach_mse_mult'] * float(w['goal_reach/mse/value'])
    tau = h['reach_frac'] * float(w['goal_reach/ceil/value'])
    if mode == 'done':
      # The worker's critic expects no gain over freezing the current match.
      v = self._worker_value(deter, stoch, goal)
      stop = (1.0 - h['gamma']) * v <= cos * (1.0 + h['done_margin'])
      return bool(stop and cos >= tau)
    return bool(cos >= tau)

  def _manager_step(self, deter, stoch, carry, is_first, mode):
    """ManagerMixin._manager_skill_step plus the worker inputs.

    Returns (goal, skill, countdown, extra) with `extra` what the worker
    head sees after the features. The manager head runs only when it
    decides (the JAX policy evaluates it every step and discards it).
    """
    h = self.hrl
    step = 0 if is_first else int(carry['countdown'])
    goal, skill = carry['goal'], carry['skill']
    K = max(1, int(h['K']))
    if h['variable']:
      update = step <= 0
      if not update and h['reach_mode']:
        update = self._reached(goal, deter, stoch)
    else:
      update = step % K == 0
    if update:
      out = self._manager_logits(deter, stoch)
      skill = self._sample_skill(out['skill'], mode)
      goal = np.asarray(self._decode_goal(skill), F32)
      if h['variable']:
        if h['dur_fixed'] > 0:
          hold = h['dur_fixed']
        else:
          hold = h['dur_min'] + self._sample_duration(out['duration'], mode)
        step = hold - 1
      else:
        step += 1
    else:
      step = step - 1 if h['variable'] else step + 1
    self.last_switch = bool(update)
    extra = [goal]
    if h['timed']:
      # Steps left including this one, normalised to [-1, 1] by the budget.
      cd = step + 1 if h['variable'] else K - ((step - 1) % K)
      cd = min(max(float(cd), 0.0), h['budget'])
      extra.append(np.array([2.0 * cd / h['budget'] - 1.0], F32))
    return goal, skill, step, extra
