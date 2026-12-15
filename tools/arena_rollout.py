"""Roll a trained arena (or robot_life) policy and record every robot, every step.

Loads a run's config and latest checkpoint, builds one world (all its robot
slots), and acts with the agent in eval mode. Records per step: the full
MuJoCo state (qpos, mocap positions) for tools/arena_video.py to replay with
the real robot meshes, and per robot: energy, position, heading, tilt,
charging, display colour, impact, distance to the charger and to the other
robot, reward; and every `--view_every` steps what each robot saw (periphery
and fovea). Saved as .npz.

  python tools/arena_rollout.py RUN_DIR OUT.npz [--seconds 150] [--seed 100] [--gpu]
"""

import argparse
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def unwrap(env):
  while hasattr(env, 'env'):
    env = env.env
  return env


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run')
  p.add_argument('out')
  p.add_argument('--seconds', type=float, default=150.0)
  p.add_argument('--seed', type=int, default=100)
  p.add_argument('--view_every', type=int, default=2)
  p.add_argument('--gpu', action='store_true')
  p.add_argument('--feel', action='store_true',
                 help='record the quantities embodied/core/feelings.py reads '
                      '(turns on agent.neuromod with rule fixed: acting is '
                      'unchanged)')
  a = p.parse_args()

  import elements
  import ruamel.yaml as yaml
  from dreamerv3 import main as dmain

  run = pathlib.Path(a.run)
  logdir = run / 'logdir' if (run / 'logdir').exists() else run
  raw = yaml.YAML(typ='safe').load((logdir / 'config.yaml').read_text())
  defaults = yaml.YAML(typ='safe').load(
      (ROOT / 'dreamerv3' / 'configs.yaml').read_text())['defaults']
  config = elements.Config(defaults).update(raw)
  config = elements.Flags(config).parse([
      '--logdir', tempfile.mkdtemp(), '--seed', str(a.seed),
      '--jax.platform', 'cuda' if a.gpu else 'cpu', '--jax.prealloc', 'False']
      + (['--agent.neuromod.enable', 'True', '--agent.neuromod.rule', 'fixed']
         if a.feel else []))
  agent = dmain.make_agent(config)
  cp = elements.Checkpoint()
  cp.agent = agent
  ckpt = logdir / 'ckpt' / (logdir / 'ckpt' / 'latest').read_text().strip()
  cp.load(str(ckpt), keys=['agent'])
  import json
  step = 0
  for line in open(logdir / 'metrics.jsonl'):
    step = max(step, int(json.loads(line).get('step', 0)))

  suite = config.task.split('_', 1)[0]
  n = int(config.env.arena.robots) if suite == 'arena' else 1
  envs = [dmain.make_env(config, i) for i in range(n)]
  base = [unwrap(e) for e in envs]
  if suite == 'arena':
    world = base[0].world
    model, data = world.model, world.data
  else:
    model, data = base[0].model, base[0].data
  keys = list(agent.obs_space)
  acts_space = dict(agent.act_space)
  zero = {k: np.zeros(v.shape, np.float32) for k, v in acts_space.items()}
  obs = [e.step({**zero, 'reset': True}) for e in envs]
  carry = agent.init_policy(n)
  hz = 65.0
  live_faces = (suite == 'arena' and config.env.arena.get('faces', False))
  if live_faces:
    # As in training (FaceHook): each robot's face on its phone screen,
    # from its own feelings readout, so the robots see each other's faces.
    from embodied.core import feelings as feel_mod
    from embodied.envs import arena as arena_mod
    live = [feel_mod.Feelings(hz, int(config.agent.horizon)) for _ in range(n)]
  steps = int(a.seconds * hz)
  rec = {k: [] for k in ('energy', 'x', 'y', 'yaw', 'theta', 'charging',
                         'display', 'impact', 'dist_charger', 'dist_other',
                         'reward', 'pad', 'first', 'qpos', 'mocap', 'pain',
                         'voice', 'hear',
                         'nm_value', 'nm_surprise', 'nm_prior_ent',
                         'nm_threat', 'nm_post_ent')}
  views = {'view_t': [], 'cam': [], 'gaze': []}
  for t in range(steps):
    batch = {k: np.stack([np.asarray(o[k]) for o in obs]) for k in keys}
    carry, acts, outs = agent.policy(carry, batch, mode='eval')
    if live_faces:
      faces = []
      for i, o in enumerate(obs):
        g = lambda k: float(np.asarray(outs[k]).reshape(n)[i])
        r = live[i].step(float(o['reward']), g('log/nm_value'),
                         g('log/nm_surprise'), g('log/nm_prior_ent'),
                         g('log/nm_threat'), float(o.get('cost', 0.0)),
                         bool(o['is_first']), post_ent=g('log/nm_post_ent'))
        faces.append((r['face_v'], r['face_a'], r['face_d'], r['face_p']))
      arena_mod.set_faces(faces)
    for key in ('nm_value', 'nm_surprise', 'nm_prior_ent', 'nm_threat',
                'nm_post_ent'):
      rec[key].append(np.asarray(outs.get('log/' + key, np.zeros(n)),
                                 np.float32).reshape(n))
    obs = []
    for i, e in enumerate(envs):
      act = {k: np.asarray(v[i]) for k, v in acts.items() if k in acts_space}
      obs.append(e.step({**act, 'reset': False}))
    for i, o in enumerate(obs):
      if o['is_last']:
        obs[i] = envs[i].step({**zero, 'reset': True})
    if suite == 'arena':
      xy = np.array([world.xy(k) for k in range(n)])
      rec['yaw'].append([world.yaw(k) for k in range(n)])
      rec['theta'].append([world.theta(k) for k in range(n)])
      rec['display'].append(np.array(world.display))
      rec['voice'].append(np.array(world.voice))
      rec['pad'].append(np.array(world.pads_xy).reshape(-1))
    else:
      b = base[0]
      xy = b._xy()[None]
      rec['yaw'].append([b._yaw()])
      rec['theta'].append([b.theta - b.theta_zero])
      rec['display'].append(np.zeros((1, 3)))
      rec['voice'].append(np.zeros((1, 4)))
      rec['pad'].append(np.array(b.charger))
    rec['qpos'].append(np.array(data.qpos))
    rec['mocap'].append(np.array(data.mocap_pos))
    rec['x'].append(xy[:, 0])
    rec['y'].append(xy[:, 1])
    for k, key in (('energy', 'log/energy'), ('charging', 'log/charging'),
                   ('impact', 'log/impact'),
                   ('dist_charger', 'log/dist_charger'),
                   ('dist_other', 'log/dist_other')):
      rec[k].append([float(o.get(key, 0.0)) for o in obs])
    rec['reward'].append([float(o['reward']) for o in obs])
    rec['pain'].append([float(o.get('cost', 0.0)) for o in obs])
    rec['hear'].append([np.asarray(o.get('hear', np.zeros(5)), np.float32) for o in obs])
    rec['first'].append([bool(o['is_first']) for o in obs])
    if t % a.view_every == 0:
      for key in ('periphery', 'fovea', 'eye'):
        if key in obs[0]:
          views.setdefault(key, []).append(np.stack([o[key] for o in obs]))
      views['gaze'].append(np.stack([o['life'][:2] for o in obs]))
      frames = ([world.frames[k] for k in range(n)] if suite == 'arena'
                else [base[0]._frame])
      views['cam'].append(np.stack(frames))
      views['view_t'].append(t)
  out = {k: np.asarray(v) for k, v in {**rec, **views}.items()}
  out['hz'] = np.float32(hz)
  out['suite'] = np.array(suite)
  out['robots'] = np.int32(n)
  out['step'] = np.int64(step)
  out['run'] = np.array(run.name)
  if suite == 'arena':
    c = config.env.arena
    out['half'] = np.float32(c.half)
    out['cam_fov'] = np.float32(c.get('cam_fov', 70.0))
    out['body'] = np.array(c.get('body', 'v1') or 'v1')
    out['eye_render'] = np.int32(c.get('render', 96))
    out['eye_fovea'] = np.int32(c.get('eye_fovea', 8))
    out['eye_reach'] = np.int32(c.get('eye_reach', 48))
    out['charger'] = np.array(c.charger)
    out['display_on'] = np.bool_(c.display)
  else:
    c = config.env.robot
    out['half'] = np.float32(c.sim_walls or 1.0)
    out['charger'] = np.array('single')
    out['display_on'] = np.bool_(False)
    out['bumper_lo'] = np.float32(c.bumper_lo)
    out['bumper_hi'] = np.float32(c.bumper_hi)
  out['horizon'] = np.int32(config.agent.horizon)  # gamma of the readout
  np.savez_compressed(a.out, **out)
  print('saved', a.out)


if __name__ == '__main__':
  main()
