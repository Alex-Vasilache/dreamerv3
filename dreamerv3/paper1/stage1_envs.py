"""Stage 1: the macro codec in the real environments (no learning).

For each environment: take action sequences (real replay where we have it,
otherwise a scripted policy), and from saved start states run
  - the real sequence, and
  - K decoded samples of its macro (each draws its own length from the bin),
restoring the simulator state before each run. Record the agent's position,
then draw the paths and measure how far decoded end points land from the real
one, against Delta.

  python -m dreamerv3.paper1.stage1_envs --out DIR [--envs pinpad,cartpole,...]
"""

import argparse
import copy
import glob
import json
import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dreamerv3.paper1 import macro  # noqa: E402

WORK = '/work/DoyaU/vasilache/work'
PINPAD_REPLAY = glob.glob(f'{WORK}/h2201_pinpad_four_*/logdir/replay')
CARTPOLE_REPLAY = f'{WORK}/jumpy_data_src/dmc_cartpole_swingup/replay'


COHERENT = False

# ----------------------------------------------------------------- adapters

class PinPad:
  name, discrete, n = 'pinpad', True, 5
  source = 'replay (h2201, trained agent)'

  def __init__(self, seed):
    from embodied.envs.pinpad import PinPad as P
    self.env = P('four', length=100000)
    self.env.random = np.random.RandomState(seed)
    self.env.step({'action': 0, 'reset': True})

  def save(self):
    return copy.deepcopy(self.env)

  def load(self, s):
    self.env = copy.deepcopy(s)

  def step(self, a):
    self.env.step({'action': int(a), 'reset': False})

  def pos(self):
    return np.array(self.env.player, float)

  def bg(self):
    lay = self.env.layout  # [x, y]
    col = {'#': (0.30, 0.34, 0.32), ' ': (1, 1, 1), '1': (1, .84, .88),
           '2': (.85, .95, .9), '3': (.99, .91, .79), '4': (.87, .9, .98)}
    img = np.array([[col.get(lay[x][y], (1, 1, 1)) for x in range(16)]
                    for y in range(14)])
    return {'img': img, 'extent': np.array([-0.5, 15.5, 13.5, -0.5])}


class Cartpole:
  name, discrete, n = 'cartpole', False, 1
  source = 'replay (h0840, DreamerV3, score ~869)'

  def __init__(self, seed):
    from dm_control import suite
    self.env = suite.load('cartpole', 'swingup', task_kwargs={'random': seed})
    self.env.reset()
    self.ph = self.env.physics

  def save(self):
    # Also the env's step counter: dm_control ends the episode after 1000
    # counted steps, and restores would otherwise keep adding to it.
    return (self.ph.get_state().copy(), float(self.ph.data.time),
            self.env._step_count, self.env._reset_next_step)

  def load(self, s):
    with self.ph.reset_context():
      self.ph.set_state(s[0])
    self.ph.data.time = s[1]
    self.env._step_count, self.env._reset_next_step = s[2], s[3]

  def step(self, a):
    self.env.step(np.asarray(a, float).reshape(1))

  def pos(self):
    x = float(self.ph.named.data.qpos['slider'][0])
    th = float(self.ph.named.data.qpos['hinge_1'][0])
    return np.array([x, th])  # cart x (m), pole angle (rad, 0 = up)

  def bg(self):
    return {}


class AntMaze:
  name, discrete, n = 'antmaze', False, 8
  source = 'scripted (smooth random torques)'

  def __init__(self, seed):
    from embodied.envs import loconav
    self.wrap = loconav.LocoNav('ant_maze_m', image=False)
    self.dm = self.wrap._env._dmenv
    self.dm._random_state = np.random.RandomState(seed)
    self.dm.reset()
    self.ph = self.dm.physics
    self.root = self.wrap._walker.root_body
    self.n = int(self.dm.action_spec().shape[0])

  def save(self):
    return (self.ph.get_state().copy(), float(self.ph.data.time),
            self.dm._reset_next_step)

  def load(self, s):
    with self.ph.reset_context():
      self.ph.set_state(s[0])
    self.ph.data.time = s[1]
    self.dm._reset_next_step = s[2]

  def step(self, a):
    self.dm.step(np.asarray(a, float))

  def pos(self):
    return np.array(self.ph.bind(self.root).xpos[:2], float)

  def bg(self):
    arena = self.dm.task._maze_arena
    layer = arena.maze.entity_layer
    walls = [(i, j) for i in range(layer.shape[0]) for j in range(layer.shape[1])
             if str(layer[i, j]) not in (' ', 'G', 'P', '.', '\n')]
    pts = np.array(arena.grid_to_world_positions(walls))[:, :2]
    s = float(arena.xy_scale)
    return {'walls': np.concatenate([pts, np.full((len(pts), 1), s)], 1),
            'crop': np.array([1.5])}


class Breakout:
  name, discrete, n = 'breakout', True, 4
  source = 'scripted (steer paddle to random targets)'

  def scripted(self, L, rng):
    """Steer the paddle toward a random target x, new target every ~20 steps;
    run from the current state, then restore it."""
    s, x0 = self.save(), self.pos()[0]
    acts, target, x = [], rng.uniform(10, 134), x0
    for _ in range(L):
      if rng.random() < 1 / 20:
        target = rng.uniform(10, 134)
      if np.isnan(x) or abs(x - target) < 6:
        a = int(rng.choice([0, 1]))  # NOOP / FIRE
      else:
        a = 2 if x < target else 3  # RIGHT / LEFT
      acts.append(a)
      self.step(a)
      x = self.pos()[0]
    self.load(s)
    return np.array(acts)

  def __init__(self, seed):
    import ale_py
    from ale_py import roms
    self.ale = ale_py.ALEInterface()
    self.ale.setInt('random_seed', seed)
    self.ale.setFloat('repeat_action_probability', 0.0)
    self.ale.setLoggerMode(ale_py.LoggerMode.Error)
    self.ale.loadROM(roms.get_rom_path('breakout'))
    self.acts = self.ale.getMinimalActionSet()
    self.ale.reset_game()
    self.ale.act(self.acts[1])  # FIRE: launch the ball

  def save(self):
    return self.ale.cloneState()

  def load(self, s):
    self.ale.restoreState(s)

  def step(self, a):
    for _ in range(4):  # frame skip 4 as in the Atari configs
      self.ale.act(self.acts[int(a)])
    if self.ale.game_over():
      self.ale.reset_game()

  def pos(self):
    # getRAM() reads back stale here, so read the paddle off the screen
    # (rows 189-192, playfield columns 8-151); centre column, same for y=0.
    row = self.ale.getScreenGrayscale()[190, 8:152]
    xs = np.nonzero(row)[0]
    x = float(xs.mean()) if len(xs) else np.nan
    return np.array([x, 0.0])

  def bg(self):
    return {}


class Crafter:
  name, discrete, n = 'crafter', True, 17
  source = 'scripted (sticky random actions)'

  def __init__(self, seed):
    import crafter
    self.env = crafter.Env(seed=seed)
    self.env.reset()

  def save(self):
    return copy.deepcopy(self.env)

  def load(self, s):
    self.env = copy.deepcopy(s)

  def step(self, a):
    _, _, done, _ = self.env.step(int(a))
    if done:
      self.env.reset()

  def pos(self):
    return np.array(self.env._player.pos, float)

  def bg(self):
    mat = self.env._world._mat_map
    names = self.env._world._mat_names
    pal = {'water': (.55, .75, .95), 'grass': (.82, .93, .78),
           'sand': (.98, .93, .78), 'tree': (.35, .6, .35),
           'stone': (.6, .6, .6), 'path': (.85, .85, .8),
           'coal': (.3, .3, .3), 'iron': (.7, .55, .45),
           'diamond': (.7, .95, .95), 'lava': (.95, .45, .3),
           'table': (.6, .45, .3), 'furnace': (.5, .4, .4)}
    img = np.ones(mat.shape + (3,))
    for i, nm in names.items():
      img[mat == i] = pal.get(nm, (1, 1, 1))
    return {'img': img.transpose(1, 0, 2),
            'extent': np.array([-0.5, mat.shape[0] - 0.5, mat.shape[1] - 0.5, -0.5]),
            'crop': np.array([14.0])}


ENVS = {'pinpad': PinPad, 'cartpole': Cartpole, 'antmaze': AntMaze,
        'breakout': Breakout, 'crafter': Crafter}


# ---------------------------------------------------------- action sources

def replay_windows(directory, L, count, rng, discrete, n):
  files = sorted(glob.glob(f'{directory}/*.npz'))
  rng.shuffle(files)
  acts, firsts = [], []
  for f in files[:400]:
    z = np.load(f)
    acts.append(z['action'])
    firsts.append(z['is_first'])
  a = np.concatenate(acts)
  first = np.concatenate(firsts)
  out = []
  while len(out) < count:
    s = int(rng.integers(0, len(a) - L))
    if first[s + 1:s + L].any():
      continue
    w = a[s:s + L]
    out.append(w.astype(int) if discrete else np.clip(w.reshape(L, n).astype(float), -1, 1))  # what the env ran
  return out


def sticky_random(L, n, rng, mean_hold=8, weights=None):
  out, a = [], int(rng.integers(n))
  for _ in range(L):
    if rng.random() < 1.0 / mean_hold:
      a = int(rng.choice(n, p=weights))
    out.append(a)
  return np.array(out)


def smooth_random(L, n, rng, tau=10.0, scale=0.9):
  x, out = rng.uniform(-1, 1, n), []
  for _ in range(L):
    x = x + (-x / tau) + np.sqrt(2 / tau) * rng.standard_normal(n) * 0.6
    out.append(np.clip(scale * x, -1, 1))
  return np.array(out)


def sequences(env, L, count, rng):
  if env.name == 'pinpad' and PINPAD_REPLAY:
    return replay_windows(PINPAD_REPLAY[0], L, count, rng, True, 5)
  if env.name == 'cartpole' and os.path.isdir(CARTPOLE_REPLAY):
    return replay_windows(CARTPOLE_REPLAY, L, count, rng, False, 1)
  if env.name == 'antmaze':
    return [smooth_random(L, env.n, rng) for _ in range(count)]
  if env.name == 'breakout':
    return [env.scripted(L, rng) for _ in range(count)]
  if env.name == 'crafter':
    w = np.full(17, 0.2 / 12)
    w[1:5] = 0.2  # mostly movement
    w[5] = 0.0
    w = w / w.sum()
    return [sticky_random(L, 17, rng, weights=w) for _ in range(count)]
  raise ValueError(env.name)


# ------------------------------------------------------------------- rollout

def rollout(env, state, acts, start_pos):
  # start_pos is read at save time: some envs (ALE screen) only refresh
  # their observation on the next step after a restore.
  env.load(state)
  path = [start_pos]
  for a in acts:
    env.step(a)
    path.append(env.pos())
  return np.array(path)


def run_env(name, lengths, starts, K, M, seed, warmup):
  rng = np.random.default_rng(seed)
  env = ENVS[name](seed)
  rec, bgs = [], []
  for si in range(starts):
    # Start states: warm up with the env's own action source.
    for a in sequences(env, warmup, 1, rng)[0]:
      env.step(a)
    state = env.save()
    start_pos = env.pos()
    bgs.append(env.bg())  # per start: Crafter makes a new world on reset
    for L in lengths:
      for real in sequences(env, L, 1, rng):
        X = macro.one_hot(real, env.n) if env.discrete else real
        C = macro.encode(X, M)
        rp = rollout(env, state, real, start_pos)
        # Continuous decodings spread by what the macro drops: the per-dim
        # rms of (real - decoded) at this length (0 for L <= M).
        noise = 0.0 if (env.discrete or L <= M) else np.sqrt(
            ((real - macro.decode(C, L)) ** 2).mean(0))
        samples, paths, agree = [], [], []
        for _ in range(K):
          s = macro.sample(C, L, rng, env.discrete, kappa=10.0, noise=noise,
                            coherent=COHERENT)
          samples.append(s)
          paths.append(rollout(env, state, s, start_pos))
          m = min(len(s), L)
          if env.discrete:
            agree.append(float((s[:m] == real[:m]).mean()))
          else:
            agree.append(float(-np.abs(s[:m] - real[:m]).mean()))
        ends = np.array([p[-1] for p in paths])
        err = np.linalg.norm(ends - rp[-1], axis=-1)
        rec.append(dict(start=si, L=L, real=rp, paths=paths,
                        err=err, disp=float(np.linalg.norm(rp[-1] - rp[0])),
                        agree=agree, bin=macro.bin_of(L, M)))
    env.load(state)
  env.bgs = bgs
  return env, rec


# -------------------------------------------------------------------- save

def save_env(env, rec, lengths, M, out):
  """One npz per env; ragged sample paths padded with NaN. Plotted by
  stage1_plot.py under the plotting venv (dreamerv3_env's matplotlib is
  broken against its numpy)."""
  T = max(macro.bin_of(L, M)[2] for L in lengths) + 1
  pad = lambda p: np.concatenate([p, np.full((T - len(p), p.shape[1]), np.nan)])
  data = {
      'name': np.array(env.name), 'source': np.array(env.source),
      'discrete': np.array(env.discrete), 'M': np.array(M),
      'lengths': np.array(lengths),
      'start': np.array([r['start'] for r in rec]),
      'L': np.array([r['L'] for r in rec]),
      'bin': np.array([r['bin'] for r in rec]),
      'real': np.stack([pad(r['real']) for r in rec]),
      'paths': np.stack([np.stack([pad(p) for p in r['paths']]) for r in rec]),
      'err': np.stack([r['err'] for r in rec]),
      'disp': np.array([r['disp'] for r in rec]),
      'agree': np.array([r['agree'] for r in rec]),
  }
  for k in env.bgs[0]:
    data['bg_' + k] = np.stack([b[k] for b in env.bgs])  # [starts, ...]
  np.savez_compressed(out / f'stage1_{env.name}.npz', **data)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--out', required=True)
  p.add_argument('--envs', default='pinpad,cartpole,antmaze,breakout,crafter')
  p.add_argument('--lengths', default='4,8,16,32,64,128')
  p.add_argument('--starts', type=int, default=6)
  p.add_argument('--K', type=int, default=16)
  p.add_argument('--M', type=int, default=8)
  p.add_argument('--warmup', type=int, default=40)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--coherent', action='store_true')
  args = p.parse_args()
  global COHERENT
  COHERENT = args.coherent
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  lengths = [int(x) for x in args.lengths.split(',')]
  for name in args.envs.split(','):
    env, rec = run_env(name, lengths, args.starts, args.K, args.M,
                       args.seed, args.warmup)
    save_env(env, rec, lengths, args.M, out)
    small = [r for r in rec if r['L'] <= args.M]
    ex = np.mean([(r['err'] < 1e-6).mean() for r in small]) if small else float('nan')
    print(name, 'exact share for L<=M:', round(float(ex), 4), flush=True)


if __name__ == '__main__':
  main()
