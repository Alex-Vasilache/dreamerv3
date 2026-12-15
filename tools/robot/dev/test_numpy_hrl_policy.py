"""Check the on-device numpy HRL policy against the real JAX agent.

`dreamerv3/deploy/numpy_policy.py` runs the HRL acting path (manager, goal
decoder, reach test, worker) when the manifest carries meta['hrl']. This test
builds the real `dreamerv3.agent.Agent` from the run's config, loads the
exported weights into it, and steps the agent's own `Agent.policy` (the very
function the actor runs) side by side with `NumpyPolicy.finish` for several
hundred steps, across manager switches and an episode reset.

Every random draw is taken from the JAX side and injected into the numpy
side -- the posterior sample, the manager's code at a switch, the worker's
action -- so everything else must agree to float precision:

  deter    the RSSM recurrence
  logit    the posterior logits
  mgrprob  the manager's per-block code distribution (every step)
  goal     the decoded goal the worker holds
  value    the worker critic the 'done' reach test asks (every step)
  mean     worker mean, stddev  worker stddev
  switch   the manager's decide/hold choice (must match exactly), and the
           countdown it carries

  # a published policy pickle (or ckpt dir) plus the run's config:
  python tools/robot/dev/test_numpy_hrl_policy.py \
      --weights <logdir>/online_shared/policy/policy_<stamp>.pkl \
      --run_config <logdir>/config.yaml --steps 400

  # or freshly initialised weights for the recipe blocks:
  python tools/robot/dev/test_numpy_hrl_policy.py --configs <blocks...>

`--reach_ceil X` overrides the reach test's running ceiling (in both sides),
to move the threshold into the range where it fires both ways.
"""

import argparse
import pathlib
import sys
import tempfile

import numpy as np
import ruamel.yaml as yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools' / 'robot' / 'dev'))

import elements  # noqa: E402


class Recorder:
  """A proxy around a ninjax module that records what its calls return.

  ninjax resolves parameters by the module's own path, fixed when it was
  built, so a plain delegating proxy leaves the parameters untouched."""

  def __init__(self, module, log, name, method='__call__'):
    object.__setattr__(self, '_m', module)
    object.__setattr__(self, '_log', log)
    object.__setattr__(self, '_name', name)
    object.__setattr__(self, '_method', method)

  def __getattr__(self, key):
    attr = getattr(self._m, key)
    if key == self._method and key != '__call__':
      def wrapped(*a, **k):
        out = attr(*a, **k)
        self._log.setdefault(self._name, []).append(out)
        return out
      return wrapped
    return attr

  def __call__(self, *a, **k):
    out = self._m(*a, **k)
    self._log.setdefault(self._name, []).append(out)
    return out


def inner(out):
  while hasattr(out, 'output'):
    out = out.output
  return out


def build_agent(config, obs_space, act_space):
  import dreamerv3.main as M

  class FakeEnv:
    def __init__(self):
      self.obs_space = dict(obs_space)
      self.act_space = dict(act_space)

    def close(self):
      pass

  orig = M.make_env
  M.make_env = lambda *a, **k: FakeEnv()
  try:
    return M.make_agent(config)
  finally:
    M.make_env = orig


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--weights', default='')
  ap.add_argument('--run_config', default='')
  ap.add_argument('--configs', nargs='+', default=[])
  ap.add_argument('--steps', type=int, default=400)
  ap.add_argument('--reset_at', type=int, default=-1,
                  help='step of a mid-run episode reset (default: steps // 2)')
  ap.add_argument('--reach_ceil', type=float, default=0.0)
  ap.add_argument('--tol', type=float, default=1e-3)
  ap.add_argument('--seed', type=int, default=0)
  args, flags = ap.parse_known_args()

  from export_policy import load_config, load_params, flatten, _is_flat
  config = load_config(args.configs, args.run_config, flags)
  scratch = tempfile.mkdtemp(prefix='hrl_parity_')
  config = config.update({
      'logdir': scratch, 'jax.platform': 'cpu', 'jax.precompile': False,
      'jax.compute_dtype': 'float32', 'jax.prealloc': False,
      'run.envs': 1, 'replicas': 1, 'replica': 0})
  assert config.agent.use_hrl, 'not an HRL config'

  import jax
  import jax.numpy as jnp
  import ninjax as nj
  from dreamerv3.deploy import export as exportlib
  from dreamerv3.deploy.numpy_policy import NumpyPolicy

  f32 = np.float32
  veckeys = exportlib.veckeys(config)
  obs_space = {k: elements.Space(f32, (2,)) for k in veckeys}
  obs_space.update(
      reward=elements.Space(f32), is_first=elements.Space(bool),
      is_last=elements.Space(bool), is_terminal=elements.Space(bool))
  if bool(config.env.robot.get('cost_obs', False)):
    obs_space['cost'] = elements.Space(f32)
  act_space = {'drive': elements.Space(f32, (2,), -1.0, 1.0)}

  agent = build_agent(config, obs_space, act_space)
  jax.config.update('jax_transfer_guard', 'allow')
  model = agent.model
  params = {k: np.asarray(v) for k, v in agent.params.items()}
  if args.weights:
    raw = load_params(args.weights)
    loaded = flatten(raw) if not _is_flat(raw) else dict(raw)
    missing = [k for k in agent.policy_keys if k not in loaded]
    assert not missing, f'weights lack policy params: {missing[:5]}'
    for k, v in loaded.items():
      if k in params:
        assert params[k].shape == np.shape(v), (k, params[k].shape, np.shape(v))
        params[k] = np.asarray(v, f32)
  if args.reach_ceil:
    params['goal_reach/ceil/value'] = np.asarray(args.reach_ceil, f32)
  pparams = {k: params[k] for k in agent.policy_keys}

  # Export exactly as the push path does, then load it on the numpy side.
  blob, meta = exportlib.pack(config, pparams)
  path = pathlib.Path(scratch) / 'policy.npz'
  path.write_bytes(blob)
  print('hrl meta:', meta['hrl'])

  inj = {}

  class Injected(NumpyPolicy):
    def _sample_onehot(self, logit):
      return inj['stoch']

    def _sample_skill(self, logits, mode):
      return inj['skill']

    def _sample_action(self, mean, stddev):
      return inj['act']

  npol = Injected(str(path))

  # The real policy, with the heads it calls recorded.
  log = {}
  model.dyn = Recorder(model.dyn, log, 'dyn', method='observe')
  model.pol = Recorder(model.pol, log, 'pol')
  model.manager_pol = Recorder(model.manager_pol, log, 'mgr')
  if hasattr(model, 'wkr_goal_val'):
    model.wkr_goal_val = Recorder(model.wkr_goal_val, log, 'val')

  def probe(carry, obs):
    log.clear()
    carry, act, out = model.policy(carry, obs, mode='train')
    rec = {}
    feat = log['dyn'][-1][2]
    rec['logit'] = feat['logit']
    dist = log['pol'][-1]['drive']
    dist = inner(dist)
    rec['mean'], rec['stddev'] = dist.mean, dist.stddev
    mgr = log['mgr'][-1]
    mgr = mgr['skill'] if isinstance(mgr, dict) else mgr
    rec['mgrlogit'] = inner(mgr).dist.logits
    if log.get('val'):
      rec['value'] = inner(log['val'][-1]).pred()
      rec['vlogit'] = inner(log['val'][-1]).logits
    return carry, act, out, rec

  pure = nj.pure(probe)
  run = jax.jit(lambda p, c, o, s: pure(p, c, o, seed=s)[1])
  init = nj.pure(model.init_policy)
  carry = init(pparams, 1, seed=0)[1]

  reset_at = args.steps // 2 if args.reset_at < 0 else args.reset_at
  rng = np.random.default_rng(args.seed)
  ncarry = npol.initial()
  worst = {}
  sw_agree = sw_total = cd_agree = 0
  n_switch = n_reach = 0
  bad_steps = []

  absw, size = {}, {}
  vdiff = []

  def err(name, a, b):
    # Relative to the tensor's largest entry, floored at 1e-3 so a head
    # that still outputs ~0 (an early critic) is judged on absolute error.
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ab = float(np.abs(a - b).max())
    rel = ab / max(1e-3, float(np.abs(a).max()))
    worst[name] = max(worst.get(name, 0.0), rel)
    absw[name] = max(absw.get(name, 0.0), ab)
    size[name] = max(size.get(name, 0.0), float(np.abs(a).max()))

  for t in range(args.steps):
    first = t == 0 or t == reset_at
    obs = {k: (rng.normal(size=(1, 2)) * 1.5).astype(f32) for k in veckeys}
    obs.update(reward=np.zeros((1,), f32), is_first=np.array([first]),
               is_last=np.array([False]), is_terminal=np.array([False]))
    if 'cost' in obs_space:
      obs['cost'] = np.zeros((1,), f32)
    prev_goal = np.asarray(ncarry['goal'])
    carry, act, out, rec = jax.tree.map(
        np.asarray, run(pparams, carry, obs, np.array([t, 7], np.uint32)))
    _, dyn, _, jact, mgr, mstep = carry
    jdeter, jstoch = dyn['deter'][0], dyn['stoch'][0]

    # numpy side, with the JAX draws injected
    inj['stoch'] = jstoch.astype(f32)
    inj['skill'] = mgr['skill'][0].astype(f32)
    inj['act'] = jact['drive'][0].astype(f32)
    nobs = {k: obs[k][0] for k in veckeys}
    deter = npol.precompute(ncarry, first)
    _, ncarry = npol.finish(nobs, ncarry, deter, mode='train', is_first=first)

    jsw = bool(out['mgr_sw'][0]) if 'mgr_sw' in out else None
    nsw = npol.last_switch
    if jsw is not None:
      sw_total += 1
      sw_agree += int(jsw == nsw)
      if jsw != nsw:
        bad_steps.append(t)
    cd_agree += int(int(mstep[0]) == int(ncarry['countdown']))
    if nsw:
      n_switch += 1
      # A switch before the hold ran out was the reach test.
      if not first and npol.hrl['variable'] and int(prev_cd) > 0:
        n_reach += 1
    prev_cd = ncarry['countdown']

    err('deter', jdeter, ncarry['deter'])
    err('logit', rec['logit'][0], npol.last_post[2])
    nlog = npol._manager_logits(ncarry['deter'], jstoch)['skill']
    err('mgrprob', np.exp(rec['mgrlogit'][0]), np.exp(nlog))
    err('goal', mgr['goal_deter'][0], ncarry['goal'])
    err('mean', rec['mean'][0], npol.last_dist[0])
    err('stddev', rec['stddev'][0], npol.last_dist[1])
    if 'value' in rec:
      # The critic is asked about the goal held before this step's decision.
      err('vlogit', rec['vlogit'][0],
          npol._worker_value_logits(ncarry['deter'], jstoch, prev_goal))
      # The two-hot mean itself only for information: it is ill-conditioned
      # in float32 while the critic is young (see _worker_value).
      nv = npol._worker_value(ncarry['deter'], jstoch, prev_goal)
      vdiff.append(abs(float(rec['value'][0]) - nv))

    if bad_steps and bad_steps[-1] == t:
      # Keep the trajectories aligned after a disagreement (reported below).
      ncarry = dict(ncarry, goal=mgr['goal_deter'][0].astype(f32),
                    skill=mgr['skill'][0].astype(f32),
                    countdown=int(mstep[0]))

  # eval mode: just that it runs and is deterministic given the carry
  ev = NumpyPolicy(str(path))
  c = ev.initial()
  for t in range(20):
    a, c = ev.step({k: np.zeros(2, f32) for k in veckeys}, c, is_first=t == 0,
                   mode='eval')
  assert np.isfinite(a).all()

  print(f'\n{"tensor":10s} {"max rel err":>12s} {"max abs err":>12s} '
        f'{"max |jax|":>10s}   ({args.steps} steps, reset at {reset_at})')
  bad = False
  for name, rel in worst.items():
    flag = '' if rel < args.tol else '   <-- FAIL'
    bad |= rel >= args.tol
    print(f'{name:10s} {rel:12.2e} {absw[name]:12.2e} {size[name]:10.3g}{flag}')
  if vdiff:
    print(f'(value     two-hot mean, informational: |jax - numpy| median '
          f'{np.median(vdiff):.2e}, max {max(vdiff):.2e})')
  print(f'switch     {sw_agree}/{sw_total} steps agree '
        f'({n_switch} decisions, {n_reach} by the reach test)'
        + (f'; disagree at {bad_steps[:10]}' if bad_steps else ''))
  print(f'countdown  {cd_agree}/{args.steps} steps agree')
  if bad or bad_steps or cd_agree != args.steps:
    print('\nMISMATCH: the numpy HRL port does not reproduce Agent.policy.')
    raise SystemExit(1)
  print(f'\nOK: numpy HRL policy matches Agent.policy within {args.tol:g} '
        'relative, switch decisions exact.')


if __name__ == '__main__':
  main()
