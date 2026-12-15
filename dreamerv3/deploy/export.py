"""Turn learner params into the .npz the phone runs.

Shared by `tools/robot/dev/export_policy.py` (offline, from a checkpoint) and by the
online actor, which exports in-process every time it installs new weights so
the bridge has something to push down. Keeping one implementation matters: the
manifest is a contract, and a phone fed a manifest built two different ways is
a bug nobody would find from the outside.
"""

import io
import json

import numpy as np

# Everything the acting path reads. Anything outside these prefixes is
# optimizer state, the decoder, or the critic -- all learner-only.
KEEP_PREFIXES = ('enc/', 'dyn/', 'pol/')
# ...except the RSSM prior, which only imagination uses. Dropping it saves
# 460KB and makes it obvious that this file cannot dream.
DROP_PREFIXES = ('dyn/prior', 'dyn/priorlogit')
# With emotion=True the file also carries what deploy/emotion.py reads: the
# prior (surprise, novelty, empowerment) and the critic and reward heads
# (valence). About 1 MB more as int8.
# cval/ is the fear critic (agent.fear; the threat critic of emotion v2), cst/
# its cost head, and retnorm/ cretnorm/ the two critics' return scales (two
# scalars each), when the run has them.
# mgr_extr_val/ (+ its valnorm) is the HRL agent's life-scale critic, the
# value the feelings readout uses under HRL (emotion.EmotionFeelings, as
# Agent.policy's log/nm_value).
EMOTION_PREFIXES = ('dyn/prior', 'val/', 'rew/', 'cval/', 'cst/', 'retnorm/',
                    'cretnorm/', 'mgr_extr_val/', 'mgr_extr_valnorm/')
# HRL (agent.use_hrl): the manager head, the goal decoder (with its VQ
# codebook), the reach test's running ceiling and the worker critic the
# 'done' reach test asks. 'pol/' is then the worker. The online learner
# publishes all of these (Agent.policy_keys), so the push path has them.
HRL_PREFIXES = ('manager_pol/', 'goal_dec/', 'goal_reach/', 'wkr_goal_val/')


# dtype='int8': kernels of at least this many entries go as int8 codes with
# one float16 scale per output channel; everything smaller (biases, norm
# scales, the 512-entry action head) goes as float16. Measured on e9662's
# weights (2026-11-03), stepping from the float32 policy's own state: int8
# per channel moves the action by 0.0015 on average (p99 0.005) against a
# policy stddev of at least 0.1, at half the bytes of float16; the action head
# alone accounts for most of that, hence the size floor. int4 was 20x worse.
INT8_MIN_SIZE = 4096
SCALE_SUFFIX = '.scale'


def quantize_int8(v):
  """Symmetric per-output-channel int8: (codes, float16 scales).

  The input axis is the second to last for every kernel here, plain
  (in, out) and blocked (blocks, in, out) alike, so one scale covers each
  output column. The scales are rounded to float16 before the codes are taken,
  so codes * scales is exactly what the phone reconstructs.
  """
  v = np.asarray(v, np.float32)
  amax = np.abs(v).max(axis=-2, keepdims=True)
  # Floored at float16's smallest subnormal: an all-zero column (a head
  # initialised with outscale 0, e.g. a young critic) otherwise got scale 0
  # and 0/0 codes. Columns above ~7.6e-6 are unaffected.
  scale = np.maximum(np.maximum(amax, 1e-12) / 127.0, 6e-8).astype(np.float16)
  codes = np.clip(np.round(v / scale.astype(np.float32)), -127, 127)
  return codes.astype(np.int8), scale


def filter_params(params, dtype='float32', emotion=False, hrl=False):
  """The acting params, as `dtype`. For 'int8' a quantized kernel `k` is
  stored as int8 codes under `k` and its scales under `k + SCALE_SUFFIX`."""
  keep = {}
  for k, v in params.items():
    wanted = k.startswith(KEEP_PREFIXES) and not k.startswith(DROP_PREFIXES)
    wanted = wanted or (hrl and k.startswith(HRL_PREFIXES))
    if not (wanted or (emotion and k.startswith(EMOTION_PREFIXES))):
      continue
    v = np.asarray(v, np.float32)
    if dtype == 'int8':
      if v.ndim >= 2 and v.size >= INT8_MIN_SIZE:
        keep[k], keep[k + SCALE_SUFFIX] = quantize_int8(v)
      else:
        keep[k] = v.astype(np.float16)
    else:
      keep[k] = v.astype(dtype)
  if not keep:
    raise ValueError(
        f'No policy params found. Keys looked like: {sorted(params)[:5]}')
  return keep


def veckeys(config):
  # Balance and drive are proprio-only; 'target' appears for the track task.
  keys = ['orientation', 'wheels']
  # The task rides in the top-level `task: robot_<task>`; env.robot has none.
  task = str(config.task).split('_', 1)[-1]
  if task == 'track':
    keys.append('target')
  if task == 'command':
    keys.append('command')
  if float(config.env.robot.get('pos_tau', 0.0)):
    keys.append('position')
  if bool(config.env.robot.get('camera', False)):
    keys.append('gaze_pos')   # where the eye looks, beside the image (CAMERA.md)
  return keys


def camera_meta(config, params):
  """meta['cnn'] and meta['camera'] for a policy with the phone camera
  (env.robot.camera; numpy_vision.py, docs/robot/CAMERA.md), or {}."""
  if 'enc/cnn0/kernel' not in params:
    return {}
  r, enc = config.env.robot, config.agent.enc.simple
  n = 0
  while f'enc/cnn{n}/kernel' in params:
    n += 1
  from dreamerv3.deploy.numpy_vision import camera_settings
  return dict(
      cnn=dict(keys=['eye'], layers=n, strided=bool(enc.strided),
               outer=bool(enc.outer), act=str(enc.act), norm=str(enc.norm)),
      camera=camera_settings(
          r.cam_eye, r.cam_fovea, r.cam_reach, r.cam_mode, r.cam_render,
          r.cam_every, r.cam_gaze, r.cam_gaze_scale, r.cam_gaze_tau_s, r.hz))


def hrl_unsupported(config):
  """Why the numpy policy cannot run this HRL agent, or '' if it can.

  The numpy port (numpy_policy.NumpyPolicy, meta['hrl']) covers the acting
  path of the Director arms we deploy: a 'onehot' manager, the Director or
  the VQ/SOM goal decoder without the Lipschitz layers, fixed-K or variable
  holds (with a pinned or a sampled duration), the cos / mse / done reach
  tests, and the HiTS countdown input. Anything else is refused here, so
  main.py keeps acting from the trainer rather than run a wrong policy.
  """
  a = config.agent
  if not bool(a.get('use_hrl', False)):
    return 'not an HRL agent'
  g = lambda k, d=None: a.get(k, d)
  vq = dict(g('goal_vq', {}) or {})
  if bool(g('mgr_cond_goalcode', False)) or bool(g('goal_soft_reuse_adapt', False)):
    return 'manager conditioned on the previous code (mgr_cond_goalcode)'
  if str(g('worker_goal_input', 'decoded')) != 'decoded':
    return 'worker_goal_input=%s' % g('worker_goal_input')
  if int(g('goal_mask_groups', 0) or 0):
    return 'goal masking (goal_mask_groups)'
  if float(g('mgr_ucb_c', 0.0) or 0.0) > 0:
    return 'selection-time UCB (mgr_ucb_c)'
  if float(g('mgr_explore_eps', 0.0) or 0.0) > 0:
    return 'eps-greedy code jumps (mgr_explore_eps)'
  if str(a.manager_policy.get('output', 'onehot')) != 'onehot':
    return 'manager output %s' % a.manager_policy.get('output')
  impl = str(g('goal_ae_impl', 'director'))
  if impl == 'vq':
    if bool(vq.get('lip', False)):
      return 'Lipschitz goal autoencoder (goal_vq.lip)'
    if bool(vq.get('mgr_ring', False)) and not bool(g('variable_goal_length')):
      return 'ring manager head (goal_vq.mgr_ring)'
    dec = a.goal_vq_dec
  elif impl == 'director':
    dec = a.goal_dec
    if str(dec.get('output', 'mse')) != 'mse':
      return 'goal_dec output %s' % dec.get('output')
  else:
    return 'goal_ae_impl=%s' % impl
  if str(dec.get('norm', 'none')) not in ('none', 'rms'):
    return 'goal decoder norm %s' % dec.get('norm')
  for name, head in (('policy', a.policy), ('manager_policy', a.manager_policy),
                     ('value', a.value), ('goal decoder', dec)):
    if str(head.get('act', 'silu')) not in ('silu', 'relu'):
      return '%s act %s' % (name, head.get('act'))
    if name != 'goal decoder' and str(head.get('norm', 'rms')) != 'rms':
      return '%s norm %s' % (name, head.get('norm'))
  if float(g('goal_reach_frac', 0.0) or 0.0) != 0.0:
    if str(g('goal_reach_mode', 'cos')) == 'done' and str(
        a.valnorm.get('impl', 'none')) != 'none':
      return 'reach test done with valnorm %s' % a.valnorm.get('impl')
  return ''


def build_hrl_meta(config, params):
  """meta['hrl']: what NumpyPolicy needs to run the manager and the worker."""
  why = hrl_unsupported(config)
  if why:
    raise NotImplementedError('numpy HRL policy: unsupported: ' + why)
  a = config.agent

  def count(fmt):
    n = 0
    while fmt.format(i=n) in params:
      n += 1
    return n

  L, C = (int(x) for x in a.skill_shape)
  variable = bool(a.get('variable_goal_length', False))
  dur_fixed = int(a.get('goal_duration_fixed', 0) or 0)
  dur_min = int(a.get('goal_duration_min', 1))
  dur_max = int(a.get('goal_duration_max', 16))
  K = max(1, int(a.manager_sample_freq))
  frac = float(a.get('goal_reach_frac', 0.0) or 0.0)
  reach = str(a.get('goal_reach_mode', 'cos')) if (variable and frac != 0.0) else ''
  impl = str(a.get('goal_ae_impl', 'director'))
  dec = a.goal_vq_dec if impl == 'vq' else a.goal_dec
  # HiTS countdown budget (ManagerMixin._countdown_budget).
  budget = (float(dur_fixed) if dur_fixed > 0 else float(dur_max)) \
      if variable else float(K)
  meta = dict(
      skill_shape=[L, C],
      variable=variable,
      K=K,
      dur_fixed=dur_fixed,
      dur_min=dur_min,
      timed=bool(a.get('worker_timed_goals', False)),
      budget=budget,
      reach_mode=reach,
      reach_frac=frac,
      reach_mse_mult=float(a.get('goal_reach_mse_mult', 2.0)),
      done_margin=float(a.get('goal_reach_done_margin', 0.0)),
      # The critic's discount, as _goal_reached takes it.
      gamma=1.0 - 1.0 / float(a.horizon),
      mgr_layers=count('manager_pol/mlp/linear{i}/kernel'),
      mgr_act=str(a.manager_policy.get('act', 'silu')),
      mgr_unimix=float(a.manager_policy.get('unimix', 0.0)),
      mgr_dict='manager_pol/head/skill/logits/kernel' in params,
      goal_dec=dict(
          kind=impl,
          layers=count('goal_dec/mlp/linear{i}/kernel'),
          norm=str(dec.get('norm', 'none')),
          act=str(dec.get('act', 'silu'))),
      val_layers=count('wkr_goal_val/mlp/linear{i}/kernel'),
      val_act=str(a.value.get('act', 'silu')),
  )
  need = ['manager_pol/mlp/linear0/kernel', 'goal_dec/mlp/linear0/kernel']
  if reach in ('cos', 'done'):
    need.append('goal_reach/ceil/value')
  if reach == 'mse':
    need.append('goal_reach/mse/value')
  if reach == 'done':
    need.append('wkr_goal_val/mlp/linear0/kernel')
  missing = [k for k in need if k not in params]
  if missing:
    raise ValueError('HRL export: params lack %s (the published policy must '
                     'carry Agent.policy_keys)' % missing)
  return meta


def build_meta(config, params):
  """The architecture facts the numpy policy needs.

  Layer counts and widths are counted off the parameters rather than read from
  the config: the config carries defaults the checkpoint may not have been
  built with (MLPHead defaults to five layers, this policy has three), and the
  weights are what the phone will actually run.
  """
  rssm = config.agent.dyn.rssm
  enc = config.agent.enc.simple

  def count(fmt):
    n = 0
    while fmt.format(i=n) in params:
      n += 1
    return n

  gru = params['dyn/dyngru/kernel']
  blocks = int(gru.shape[0])
  deter = int(params['dyn/dyngru/bias'].shape[0] // 3)
  classes = int(rssm.classes)
  stoch = int(params['dyn/obslogit/bias'].shape[0] // classes)
  act_dim = int(params['dyn/dynin2/kernel'].shape[0])
  obs_keys = sorted(veckeys(config))
  in_dim = int(params['enc/mlp0/kernel'].shape[0])
  assert in_dim == 2 * len(obs_keys), (
      f'encoder takes {in_dim} inputs but {obs_keys} imply {2 * len(obs_keys)}')

  meta = dict(
      deter=deter,
      stoch=stoch,
      classes=classes,
      blocks=blocks,
      unimix=float(rssm.unimix),
      obslayers=count('dyn/obs{i}/kernel'),
      dynlayers=count('dyn/dynhid{i}/kernel'),
      enc_layers=count('enc/mlp{i}/kernel'),
      pol_layers=count('pol/mlp/linear{i}/kernel'),
      symlog=bool(enc.symlog),
      obs_keys=obs_keys,
      act_key='drive',
      act_dim=act_dim,
      # bounded_normal: stddev = (hi-lo)*sigmoid(raw+2)+lo.
      minstd=float(config.agent.policy.get('minstd', 1.0)),
      maxstd=float(config.agent.policy.get('maxstd', 1.0)),
      # The observation scaling from embodied/envs/robot.py:_obs. It travels
      # with the weights because the phone has to reproduce it exactly: a
      # policy fed differently-scaled inputs than it was trained on is wrong in
      # a way nothing downstream can detect. One source of truth, shipped.
      obs_scale=dict(
          theta_zero=float(config.env.robot.theta_zero),
          obs_theta_scale=float(config.env.robot.obs_theta_scale),
          obs_rate_scale=float(config.env.robot.obs_rate_scale),
          obs_wheel_scale=float(config.env.robot.obs_wheel_scale),
          obs_clip=float(config.env.robot.obs_clip),
          # The leaky wheel distance (robot.py:track_position), when observed.
          **(dict(
              pos_tau=float(config.env.robot.pos_tau),
              obs_pos_scale=float(config.env.robot.obs_pos_scale),
              pos_jump=float(config.env.robot.pos_jump),
              hz=float(config.env.robot.hz),
          ) if float(config.env.robot.get('pos_tau', 0.0)) else {}),
      ),
  )
  # Camera: the conv encoder and the eye's settings, and the gaze head
  # beside the wheels'. Absent without the camera, so the manifest and the
  # signature of a proprio policy are unchanged.
  meta.update(camera_meta(config, params))
  heads = sorted({k.split('/')[2] for k in params
                  if k.startswith('pol/head/') and k.endswith('/mean/kernel')})
  if len(heads) > 1:
    meta['act_keys'] = heads
  if bool(config.agent.get('use_hrl', False)):
    # The worker head (pol/) takes the goal after the features; the manager
    # runs on its own (numpy_policy.NumpyPolicy._manager_step). Absent for a
    # flat agent, so its manifest and signature are unchanged.
    meta['hrl'] = build_hrl_meta(config, params)
  meta['signature'] = '|'.join(
      f'{k}={meta[k]}' for k in sorted(meta) if k != 'signature')
  return meta


def pack(config, params, dtype='float32', emotion=False):
  """Return (npz_bytes, meta) for the policy params in `params`. The phone
  loads any float dtype, and int8 codes with their scales, into float32, so
  `dtype` only sets the bytes sent. int8 is also deflated: the codes compress
  by ~7%, float32 and float16 by nothing worth the time."""
  arrays, meta = pack_arrays(config, params, dtype, emotion)
  return encode(meta, arrays, compress=(dtype == 'int8')), meta


def pack_arrays(config, params, dtype='float32', emotion=False):
  """The arrays `pack` would send, and their meta, not yet encoded."""
  hrl = bool(config.agent.get('use_hrl', False))
  if hrl and emotion and not any(k.startswith(('val/', 'mgr_extr_val/'))
                                 for k in params):
    # The phone's emotion models read a critic: val/ (flat) or, for the
    # feelings readout under HRL, mgr_extr_val/. Without either the weights
    # go without the emotion heads rather than with a manifest the phone's
    # emotion model would fail on.
    emotion = False
  keep = filter_params(params, dtype, emotion, hrl)
  meta = build_meta(config, keep)
  if emotion:
    # The critic's discount, for the TD error: 1 - 1/horizon steps.
    r = config.env.robot
    horizon = (float(r.horizon_s) * float(r.hz) if float(r.get('horizon_s', 0))
               else float(config.agent.horizon))
    # v2 (deploy/emotion.py EmotionV2) also needs the actor's pain weight
    # and the return scales' floor (agent.retnorm.limit).
    fear = config.agent.get('fear', {}) or {}
    meta['emotion'] = dict(
        gamma=1.0 - 1.0 / horizon,
        fear_weight=float(fear.get('weight', 0.0)),
        ret_limit=float(config.agent.retnorm.get('limit', 1.0)),
        # The feelings readout (emotion.EmotionFeelings): its TD discount
        # and, under HRL, how to denormalise mgr_extr_val (Normalize.stats).
        horizon=horizon,
        valnorm={k: config.agent.valnorm.get(k, d) for k, d in (
            ('impl', 'none'), ('rate', 0.01), ('limit', 1e-8),
            ('debias', True))})
    meta['signature'] = '|'.join(
        f'{k}={meta[k]}' for k in sorted(meta) if k != 'signature')
  return keep, meta


# Delta pushes. A delta names the push it builds on (`__base__`) and holds,
# for every array the base has in the same shape and dtype, only how it
# changed: int8 codes as their difference mod 256 (`<key>@d`, uint8), float16
# arrays as the XOR of their bits (`<key>@x`, uint16), both zero where nothing
# changed. Everything else goes whole. The phone rebuilds the full push
# exactly (numpy_policy.expand_delta), so deltas never accumulate error. On
# e10100's weights (2026-11-03) half the int8 codes move between pushes 2 s
# apart, nearly all by one step, which deflates to ~1/3 of the full push
# (553 KB vs 1.3 MB for pushes 6 s apart).
DELTA_INT8 = '@d'
DELTA_XOR = '@x'


def encode(meta, arrays, stamp=None, base=None, compress=True):
  """npz bytes for `arrays`. With `stamp`, the push records its own stamp
  (`__stamp__`), which a later delta checks its base against. With `base` =
  (base_stamp, base_arrays), a delta against those arrays."""
  out = {'__meta__': np.array(json.dumps(meta))}
  if stamp is not None:
    out['__stamp__'] = np.array(str(stamp))
  if base is not None:
    out['__base__'] = np.array(str(base[0]))
  for k, v in arrays.items():
    old = None if base is None else base[1].get(k)
    if old is not None and old.shape == v.shape and old.dtype == v.dtype:
      if v.dtype == np.int8:
        out[k + DELTA_INT8] = v.view(np.uint8) - old.view(np.uint8)
        continue
      if v.dtype == np.float16:
        out[k + DELTA_XOR] = v.view(np.uint16) ^ old.view(np.uint16)
        continue
    out[k] = v
  buffer = io.BytesIO()
  (np.savez_compressed if compress else np.savez)(buffer, **out)
  return buffer.getvalue()
