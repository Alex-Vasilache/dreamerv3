"""Check the phone's eye (deploy/numpy_vision.py) against the trainer's.

Three checks, then timings:

  retina   numpy_vision.Retina == embodied/envs/retina.Retina, pixel exact,
           on random frames and gazes, for the arena's retina (192 px frame,
           48 px out, fovea 4, reach 96, ecc) and the original linear one.
  policy   the real `Agent.policy` (built from `robot robot_camera`, freshly
           initialised or with --weights) side by side with NumpyPolicy on
           the exported .npz, for --steps steps of camera observations: the
           image goes through numpy_vision.Eye on a moving synthetic scene,
           the gaze follows the JAX policy's gaze action. Every random draw
           (posterior sample, action) is taken from the JAX side and injected
           into the numpy side, so tokens, deter, logits and both action
           heads must agree to float precision.
  export   int8 export (the push path's weights_dtype int8) moves the action
           mean by how much, for information.

Timings (this CPU): conv encoder, retina sample, set_frame, the full numpy
policy step with and without the camera. ONDEVICE_POLICY.md has the proprio
step on the Pixel 3a (3.49 ms); scale by the ratio printed here.

  python tools/robot/dev/test_numpy_vision.py                 # flat, fresh weights
  python tools/robot/dev/test_numpy_vision.py --configs robot robot_camera \
      --weights <logdir>/online_shared/policy/policy_<stamp>.pkl
"""

import argparse
import pathlib
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools' / 'robot' / 'dev'))
sys.path.insert(0, str(ROOT / 'dreamerv3' / 'deploy'))

import elements  # noqa: E402


def scene(t, n=192):
  """A synthetic camera frame: a gradient floor, a moving bright disc and
  noise, so the retina and the conv layers see structure everywhere."""
  y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
  cx, cy = 0.5 + 0.3 * np.sin(0.07 * t), 0.5 + 0.2 * np.cos(0.05 * t)
  disc = (((x - cx) ** 2 + (y - cy) ** 2) < 0.01).astype(np.float32)
  rng = np.random.default_rng(t)
  img = np.stack([80 + 120 * y + 150 * disc, 60 + 100 * x, 90 + 40 * disc],
                 -1) + rng.normal(0, 8, (n, n, 3))
  return np.clip(img, 0, 255).astype(np.uint8)


def check_retina():
  from embodied.envs.retina import Retina as R0
  from numpy_vision import Retina as R1
  rng = np.random.default_rng(0)
  bad = 0
  for cfg in [(192, 48, 4, 96, 'ecc'), (96, 48, 8, 48, 'linear')]:
    a, b = R0(*cfg[:4], mode=cfg[4]), R1(*cfg[:4], mode=cfg[4])
    for i in range(200):
      f = rng.integers(0, 256, (cfg[0], cfg[0], 3), dtype=np.uint8)
      g = rng.uniform(-1, 1, 2) if i % 2 else np.round(rng.uniform(-1, 1, 2) * 8) / 8
      bad += int((a(f, g) != b(f, g)).sum())
  print(f'retina     {bad} pixels differ (400 frames x 48 x 48 x 3)')
  return bad == 0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--configs', nargs='+', default=['robot', 'robot_camera'])
  ap.add_argument('--weights', default='')
  ap.add_argument('--steps', type=int, default=60)
  ap.add_argument('--tol', type=float, default=1e-3)
  args, flags = ap.parse_known_args()

  ok = check_retina()

  from export_policy import load_config, load_params, flatten, _is_flat
  from test_numpy_hrl_policy import build_agent, Recorder, inner
  config = load_config(args.configs, '', flags)
  scratch = tempfile.mkdtemp(prefix='vision_parity_')
  config = config.update({
      'logdir': scratch, 'jax.platform': 'cpu', 'jax.precompile': False,
      'jax.compute_dtype': 'float32', 'jax.prealloc': False,
      'run.envs': 1, 'replicas': 1, 'replica': 0})
  assert config.env.robot.camera, 'camera off in this config'
  assert not config.agent.use_hrl, 'flat agents only here (HRL: same hooks)'

  import jax
  import ninjax as nj  # noqa: F401
  from dreamerv3.deploy import export as exportlib
  from embodied.envs.robot import SmartphoneRobot
  from numpy_policy import NumpyPolicy
  from numpy_vision import Eye

  # The spaces exactly as the env declares them (it opens no socket here).
  kw = {k: v for k, v in dict(config.env.robot).items()
        if not k.startswith(('sim', 'life')) and k not in (
            'repeat', 'horizon_s', 'use_logdir')}
  env = SmartphoneRobot(config.task.split('_', 1)[1], **kw)
  internal = ('log/', 'executed/')
  obs_space = {k: v for k, v in env.obs_space.items()
               if not k.startswith(internal)}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  print('obs', {k: v.shape for k, v in obs_space.items()})
  print('act', {k: v.shape for k, v in act_space.items()})

  agent = build_agent(config, obs_space, act_space)
  jax.config.update('jax_transfer_guard', 'allow')
  model = agent.model
  params = {k: np.asarray(v) for k, v in agent.params.items()}
  if args.weights:
    raw = load_params(args.weights)
    loaded = flatten(raw) if not _is_flat(raw) else dict(raw)
    for k, v in loaded.items():
      if k in params:
        assert params[k].shape == np.shape(v), (k, params[k].shape, np.shape(v))
        params[k] = np.asarray(v, np.float32)
  pparams = {k: params[k] for k in agent.policy_keys}

  blob, meta = exportlib.pack(config, pparams)
  path = pathlib.Path(scratch) / 'policy.npz'
  path.write_bytes(blob)
  print('meta cnn', meta['cnn'], 'act_keys', meta.get('act_keys'),
        'obs_keys', meta['obs_keys'])
  print('meta camera', meta['camera'])
  print(f'export     {len(blob) / 1e6:.2f} MB float32')

  inj = {}

  class Injected(NumpyPolicy):
    def _sample_onehot(self, logit):
      return inj['stoch']

    def _sample_action(self, mean, stddev):
      return inj['act']

  npol = Injected(str(path))
  keys = meta['act_keys']

  log = {}
  model.enc = Recorder(model.enc, log, 'enc')
  model.dyn = Recorder(model.dyn, log, 'dyn', method='observe')
  model.pol = Recorder(model.pol, log, 'pol')

  def probe(carry, obs):
    log.clear()
    carry, act, out = model.policy(carry, obs, mode='train')
    rec = dict(tokens=log['enc'][-1][2], logit=log['dyn'][-1][2]['logit'])
    for k in keys:
      d = inner(log['pol'][-1][k])
      rec[f'mean_{k}'], rec[f'std_{k}'] = d.mean, d.stddev
    return carry, act, rec

  pure = nj.pure(probe)
  run = jax.jit(lambda p, c, o, s: pure(p, c, o, seed=s)[1])
  carry = nj.pure(model.init_policy)(pparams, 1, seed=0)[1]

  eye = Eye(**meta['camera'])
  t_frame = [0]
  eye.source = lambda: (t_frame[0], scene(t_frame[0]))
  rng = np.random.default_rng(0)
  ncarry = npol.initial()
  worst = {}
  veck = meta['obs_keys']
  f32 = np.float32
  for t in range(args.steps):
    t_frame[0] = t // 2 * 2       # the camera's own clock
    first = t == 0
    o = eye.observe()
    obs = {k: (rng.normal(size=(1, 2)) * 1.5).astype(f32)
           for k in veck if k != 'gaze_pos'}
    obs['gaze_pos'] = o['gaze_pos'][None]
    obs['eye'] = o['eye'][None]
    obs.update(reward=np.zeros((1,), f32), is_first=np.array([first]),
               is_last=np.array([False]), is_terminal=np.array([False]))
    if 'cost' in obs_space:
      obs['cost'] = np.zeros((1,), f32)
    carry, act, rec = jax.tree.map(
        np.asarray, run(pparams, carry, obs, np.array([t, 7], np.uint32)))
    jdeter = carry[1]['deter'][0]
    inj['stoch'] = carry[1]['stoch'][0].astype(f32)
    inj['act'] = np.concatenate([act[k][0] for k in keys]).astype(f32)
    nobs = {k: obs[k][0] for k in veck}
    nobs['eye'] = obs['eye'][0]
    tokens = npol._encode(nobs)
    deter = npol.precompute(ncarry, first)
    nact, ncarry = npol.finish(nobs, ncarry, deter, mode='train')
    n = {k: v for k, v in zip(('mean', 'std'), npol.last_dist)}
    off = 0
    pairs = [('tokens', rec['tokens'][0], tokens), ('deter', jdeter, deter),
             ('logit', rec['logit'][0], npol.last_post[2])]
    for k in keys:
      d = act_space[k].shape[0]
      pairs += [(f'mean_{k}', rec[f'mean_{k}'][0], n['mean'][off:off + d]),
                (f'std_{k}', rec[f'std_{k}'][0], n['std'][off:off + d])]
      off += d
    for name, a, b in pairs:
      a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
      rel = float(np.abs(a - b).max()) / max(1e-3, float(np.abs(a).max()))
      worst[name] = max(worst.get(name, 0.0), rel)
    eye.move(act['gaze'][0] if 'gaze' in act else None)

  print(f'\n{"tensor":12s} {"max rel err":>12s}   ({args.steps} steps, '
        f'{eye.frames} camera frames, final gaze {np.round(eye.gaze, 3)})')
  for name, rel in worst.items():
    flag = '' if rel < args.tol else '   <-- FAIL'
    ok &= rel < args.tol
    print(f'{name:12s} {rel:12.2e}{flag}')

  # int8 export, as pushed with weights_dtype int8: how far the action moves.
  blob8, _ = exportlib.pack(config, pparams, dtype='int8')
  p8 = pathlib.Path(scratch) / 'policy8.npz'
  p8.write_bytes(blob8)
  q = NumpyPolicy(str(p8))
  ref = NumpyPolicy(str(path))
  o = eye.observe(advance=False)
  nobs = {k: np.zeros(2, f32) for k in veck}
  nobs.update(gaze_pos=o['gaze_pos'], eye=o['eye'])
  c = ref.initial()
  for _ in range(5):
    _, c = ref.step(nobs, c, mode='eval')
  m_ref = ref._actor(c['deter'], c['stoch'], 'eval')
  m_q = q._actor(c['deter'], c['stoch'], 'eval')
  print(f'\nexport     int8 {len(blob8) / 1e6:.2f} MB; action mean moves by '
        f'{np.abs(m_ref - m_q).max():.4f} (max over {len(m_ref)} dims)')

  # Timings on this CPU.
  def timeit(fn, n=200):
    for _ in range(5):
      fn()
    t0 = time.perf_counter()
    for _ in range(n):
      fn()
    return (time.perf_counter() - t0) / n * 1e3

  img = o['eye']
  conv = ref._conv if getattr(ref, '_conv', None) else None
  ref.image_tokens(nobs)
  conv = ref._conv
  frame = scene(3)
  c = ref.initial()
  t_conv = timeit(lambda: conv.encode(img))
  t_set = timeit(lambda: eye.retina.set_frame(frame))
  t_samp = timeit(lambda: eye.retina.sample((0.1, -0.2)))
  t_step = timeit(lambda: ref.step(dict(nobs, eye=img.copy()), c))
  # The same policy without the camera half: the proprio step it replaces.
  t_rest = timeit(lambda: (ref._core(c['deter'], c['stoch'], c['prevact']),
                           ref._obs_stoch(c['deter'], np.zeros(
                               ref.w['dyn/obs0/kernel'].shape[0]
                               - ref.meta['deter'], f32)),
                           ref._actor(c['deter'], c['stoch'], 'train')))
  # The proprio policy of the same size (no conv, no gaze head, 4 inputs):
  # what ONDEVICE_POLICY.md timed on the Pixel 3a at 3.49 ms per step.
  pro = NumpyPolicy()
  pro.meta = dict(ref.meta, obs_keys=['orientation', 'wheels'], act_dim=2)
  pro.meta.pop('cnn'), pro.meta.pop('act_keys', None), pro.meta.pop('camera')
  w = {k: v for k, v in ref.w.items()
       if not k.startswith(('enc/cnn', 'pol/head/gaze'))}
  rng2 = np.random.default_rng(1)
  deter = ref.meta['deter']
  w['enc/mlp0/kernel'] = ref.w['enc/mlp0/kernel'][2:]
  w['dyn/obs0/kernel'] = rng2.normal(
      0, 0.02, (deter + ref.w['enc/mlp0/kernel'].shape[1],
                ref.w['dyn/obs0/kernel'].shape[1])).astype(f32)
  w['dyn/dynin2/kernel'] = ref.w['dyn/dynin2/kernel'][:2]
  pro.w = w
  pc = pro.initial()
  pobs = {k: np.zeros(2, f32) for k in ('orientation', 'wheels')}
  t_pro = timeit(lambda: pro.step(pobs, pc))
  scale = 3.49 / t_pro
  print(f'\ntiming (this CPU, ms): conv encoder {t_conv:.3f}  retina sample '
        f'{t_samp:.3f}  set_frame {t_set:.3f}  full camera step {t_step:.3f}  '
        f'(rest of the step {t_rest:.3f})  proprio step {t_pro:.3f}')
  print(f'Pixel 3a estimate (x{scale:.1f}, the proprio step there / here): '
        f'camera step {t_step * scale:.1f} ms = conv {t_conv * scale:.1f} + '
        f'retina {t_samp * scale:.1f} + the rest; set_frame {t_set * scale:.1f}'
        f' ms per camera frame')
  # PolicyRunner: prepare() (GRU + conv ahead of the sensors) must not
  # change what act() decides; and how the step splits between the two.
  from policy_runner import PolicyRunner
  sensors = dict(theta=0.01, angular_velocity=0.1, wheel_speed_l=10.0,
                 wheel_speed_r=-10.0)
  acts = []
  for ahead in (False, True):
    r = PolicyRunner(str(path))
    r.mode = 'eval'
    r.eye.source = lambda: (t_frame[0], scene(t_frame[0]))
    out, ms_act, ms_pre = [], [], []
    for t in range(40):
      t_frame[0] = t // 3     # the newest frame when this step's image forms
      _, a = r.act(sensors)
      out.append(a + list(r.gaze_act))
      ms_act.append(r.last_ms)
      if ahead:
        t_frame[0] = (t + 1) // 3   # prepare() forms the next step's image
        r.prepare()
        ms_pre.append(r.last_prepare_ms)
    acts.append(np.array(out))
  same = float(np.abs(acts[0] - acts[1]).max())
  print(f'runner     prepare() ahead changes the actions by {same:.2e}; '
        f'act {np.median(ms_act):.3f} ms after prepare {np.median(ms_pre):.3f}'
        f' ms (this CPU), gaze actions present: {acts[1].shape[1] == 4}')
  ok &= same < 1e-5

  print('\n' + ('OK: numpy camera policy matches Agent.policy within %g '
                'relative; retina exact.' % args.tol if ok else
                'MISMATCH: see above.'))
  if not ok:
    raise SystemExit(1)


if __name__ == '__main__':
  main()
