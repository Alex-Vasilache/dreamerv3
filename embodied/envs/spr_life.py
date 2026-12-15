"""A life in Tojo's SPR arena: energy, a charger that moves, a partner.

AFFECT_PLAN.md Stage 2, first world. The body, arena, PID balance loop and
camera-derived observations are Tojo's `SPRNavEnv` (tojo-soraai/smartphone-
robot-android, branch rl-sim2real, apps/rlSim2Real/training/env.py); this file
only replaces the task. Point `SPR_SIM_DIR` (or `sim_dir`) at that training
directory; the default is the sibling worktree `../spr-rlsim2real`.

Tojo's episode ends at the first goal. Here an episode is a life:

* Energy E in [0, 1] drains at rest in `drain_s` seconds, faster while
  driving (`drain_move` x extra at full speed). E = 0 is death.
* Stopping on the charger refills E at `charge_s` seconds for a full charge.
  When E is full, or after `charge_max_s` on it, the charger is used up and
  moves elsewhere.
* Stopping face to face with the partner (Tojo's QR scan) is a mating: reward
  `mate_r`, after which the partner moves away and is not receptive for
  `refractory_s` (it can be seen, but facing it does nothing).
* Falling forward is death.
* `move_per_min`: the charger and the partner also move on their own, a
  Poisson hazard per minute each. This is the rate of change of the world,
  the knob Stage 1 needs: with 0 the best route is fixed within a life.
* `season_per_min`: unannounced seasons. The drain rate switches between
  x`season_lo` and x`season_hi` at this hazard (unexpected change: how
  urgent food is changes, nothing visible marks it).
* `empty_p`: each charger the robot finds is empty with this probability and
  moves away after `empty_s` on it (expected uncertainty: noise in what a
  visit yields, at a fixed rate).

Reward (homeostatic, Keramati & Gutkin 2014): r = k (D(E_prev) - D(E)) with
drive D(E) = (1 - E)^2, plus `mate_r` per mating, `death_r` at death, and
`bump_r` per bump into the partner. Charging when hungry is worth more than
when full, and draining costs more as E falls.

Actions: `act` 'nav' gives (speed, turn, brake) with nominal PID gains; 'full'
is Tojo's 6-d action with the gain offsets.
Observations: Tojo's 20-d `vec` (compass, wheels, IMU, detector boxes for
charger / partner / wall / corner, charger memory) and `energy`.
"""

import math
import os
import pathlib
import sys

import elements
import embodied
import numpy as np


def _import_tojo(sim_dir):
  if not sim_dir:
    sim_dir = os.environ.get('SPR_SIM_DIR', '')
  if not sim_dir:
    here = pathlib.Path(__file__).resolve()
    # <repo>/embodied/envs/spr_life.py -> sibling worktree of the repo.
    sim_dir = here.parents[3] / 'spr-rlsim2real/apps/rlSim2Real/training'
  sim_dir = str(sim_dir)
  if sim_dir not in sys.path:
    sys.path.insert(0, sim_dir)
  import env as tojo  # noqa
  return tojo


class SPRLife(embodied.Env):

  def __init__(
      self, task='life', life_s=300.0, drain_s=60.0, drain_move=1.0,
      charge_s=3.0, charge_max_s=6.0, energy0=0.6, mate_r=1.0,
      refractory_s=20.0, death_r=-1.0, bump_r=-0.1, drive_k=4.0,
      move_per_min=0.0, season_per_min=0.0, season_lo=0.5, season_hi=2.0,
      empty_p=0.0, empty_s=1.0, zone=0.0, act='nav', domain_rand=True,
      sim_dir='', seed=None, logdir=None):
    del logdir
    self.task = task
    self.tojo = tojo = _import_tojo(sim_dir)
    self.dt = tojo.MJ_DT * tojo.MACRO_STEPS
    self.life_steps = int(round(life_s / self.dt))
    self.drain = self.dt / drain_s
    self.drain_move = drain_move
    self.charge = self.dt / charge_s
    self.charge_max = int(round(charge_max_s / self.dt))
    self.energy0 = energy0
    self.mate_r, self.death_r, self.bump_r = mate_r, death_r, bump_r
    self.drive_k = drive_k
    self.refractory = int(round(refractory_s / self.dt))
    self.move_p = 1.0 - math.exp(-move_per_min * self.dt / 60.0)
    self.season_p = 1.0 - math.exp(-season_per_min * self.dt / 60.0)
    self.seasons = (float(season_lo), float(season_hi))
    self.empty_p = float(empty_p)
    self.empty_steps = int(round(empty_s / self.dt))
    self.act_mode = act
    self.env = tojo.SPRNavEnv(
        max_steps=1 << 30, domain_rand=domain_rand)
    self.env.set_curriculum(zone)
    self.rng = np.random.default_rng(seed)
    self.done = True
    self.counts = {}

  @property
  def obs_space(self):
    spaces = {
        'vec': elements.Space(np.float32, (self.tojo.OBS_DIM,)),
        'energy': elements.Space(np.float32, (1,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
    }
    for k in ('energy', 'charging', 'charges', 'matings', 'moves', 'receptive',
              'season', 'empty',
              'upright', 'speed', 'dist_charger', 'dist_partner', 'age_s'):
      spaces[f'log/{k}'] = elements.Space(np.float32)
    return spaces

  @property
  def act_space(self):
    dim = 3 if self.act_mode == 'nav' else self.tojo.ACT_DIM
    return {
        'reset': elements.Space(bool),
        'action': elements.Space(np.float32, (dim,), -1.0, 1.0),
    }

  # -- life ------------------------------------------------------------------

  def _drive(self, e):
    return (1.0 - e) ** 2

  def _reset(self):
    seed = int(self.rng.integers(2 ** 31))
    obs, _ = self.env.reset(seed=seed)
    self.t = 0
    self.energy = self.energy0
    self.on_charger = 0
    self.refr = 0
    self.season = 1.0 if not self.season_p else float(
        self.seasons[int(self.rng.integers(2))])
    self.empty = bool(self.rng.random() < self.empty_p)
    self.done = False
    self.counts = dict(charges=0, matings=0, moves=0)
    return self._obs(obs, 0.0, first=True)

  def step(self, action):
    if action['reset'] or self.done:
      return self._reset()
    a = np.asarray(action['action'], np.float32)
    if self.act_mode == 'nav':
      full = np.zeros(self.tojo.ACT_DIM, np.float32)
      full[0], full[1], full[5] = a[0], a[1], a[2]
      a = full
    obs, _, _, _, info = self.env.step(a)
    self.t += 1
    tojo, env = self.tojo, self.env

    speed = abs(float(obs[2])) / tojo.V_MAX
    e_prev = self.energy
    if self.season_p and self.rng.random() < self.season_p:
      self.season = self.seasons[1] if self.season == self.seasons[0] else (
          self.seasons[0])
    self.energy -= self.season * self.drain * (
        1.0 + self.drain_move * min(speed, 1.0))
    on_pad = info['charger_dwell'] >= tojo.DWELL_STEPS
    charging = on_pad and not self.empty
    moved = 0.0
    if on_pad and self.empty:
      self.on_charger += 1
      if self.on_charger >= self.empty_steps:
        self._move('charger')
        moved = 1.0
    elif charging:
      self.energy += self.charge
      self.on_charger += 1
      if self.energy >= 1.0 or self.on_charger >= self.charge_max:
        self.counts['charges'] += 1
        self._move('charger')
        moved = 1.0
    else:
      self.on_charger = 0
    self.energy = float(np.clip(self.energy, 0.0, 1.0))
    reward = self.drive_k * (self._drive(e_prev) - self._drive(self.energy))

    mated = 0.0
    if self.refr > 0:
      self.refr -= 1
      env._qr_dwell = 0
    elif info['qr_dwell'] >= tojo.DWELL_STEPS:
      mated = 1.0
      reward += self.mate_r
      self.counts['matings'] += 1
      self.refr = self.refractory
      self._move('partner')
    if info['bump_fired']:
      reward += self.bump_r

    for which in ('charger', 'partner'):
      if self.move_p and self.rng.random() < self.move_p:
        self._move(which)
        moved = 1.0

    dead = bool(info['fell']) or self.energy <= 0.0
    if dead:
      reward += self.death_r
    last = dead or self.t >= self.life_steps
    self.done = last
    self._info = dict(charging=float(charging), mated=mated, moved=moved,
                      upright=float(info['upright']), speed=speed)
    return self._obs(obs, reward, last=last, terminal=dead)

  def _move(self, which):
    """Put the charger or the partner somewhere new, away from the robot."""
    tojo, env = self.tojo, self.env
    sq = env._spr_qpos
    robot = np.array(env.data.qpos[sq: sq + 2])
    chg = np.array(env.data.mocap_pos[env._chg_mocap, :2])
    par = np.array(env.data.mocap_pos[env._partner_mocap, :2])
    half = np.array([tojo.ARENA_HALF_X, tojo.ARENA_HALF_Y])
    lane_lim = half - tojo.ROBOT_CLEARANCE
    for _ in range(10000):
      if which == 'charger':
        xy = self.rng.uniform(-(half - tojo.CHARGER_WALL_MARGIN),
                              half - tojo.CHARGER_WALL_MARGIN)
        if (np.linalg.norm(xy - robot) < tojo.CHARGER_START_MIN or
            np.linalg.norm(xy - par) < tojo.GOAL_SEP_MIN):
          continue
        env.data.mocap_pos[env._chg_mocap, :2] = xy
        env._charger_dwell = 0
        self.empty = bool(self.rng.random() < self.empty_p)
        break
      xy = self.rng.uniform(-(half - tojo.PARTNER_WALL_MARGIN),
                            half - tojo.PARTNER_WALL_MARGIN)
      yaw = float(self.rng.uniform(0.0, 2 * math.pi))
      if (np.linalg.norm(xy - robot) < tojo.PARTNER_START_MIN or
          np.linalg.norm(xy - chg) < tojo.GOAL_SEP_MIN):
        continue
      lane = tojo._partner_front_lane(xy, yaw)
      if np.any(np.abs(lane) > lane_lim):
        continue
      env.data.mocap_pos[env._partner_mocap, :2] = xy
      env.data.mocap_quat[env._partner_mocap] = tojo._partner_quat(yaw)
      env._qr_dwell = 0
      break
    env._update_goal_hulls()
    self.on_charger = 0
    self.counts['moves'] += 1

  def _obs(self, vec, reward, first=False, last=False, terminal=False):
    env = self.env
    sq = env._spr_qpos
    robot = np.array(env.data.qpos[sq: sq + 2])
    info = getattr(self, '_info', {}) if not first else {}
    return dict(
        vec=np.asarray(vec, np.float32),
        energy=np.array([self.energy], np.float32),
        reward=np.float32(reward),
        is_first=first, is_last=last, is_terminal=terminal,
        **{'log/energy': np.float32(self.energy),
           'log/charging': np.float32(info.get('charging', 0.0)),
           'log/charges': np.float32(self.counts.get('charges', 0)),
           'log/matings': np.float32(self.counts.get('matings', 0)),
           'log/moves': np.float32(self.counts.get('moves', 0)),
           'log/age_s': np.float32(self.t * self.dt),
           'log/receptive': np.float32(self.refr == 0),
           'log/season': np.float32(getattr(self, 'season', 1.0)),
           'log/empty': np.float32(getattr(self, 'empty', False)),
           'log/upright': np.float32(info.get('upright', 0.0)),
           'log/speed': np.float32(info.get('speed', 0.0)),
           'log/dist_charger': np.float32(np.linalg.norm(
               env.data.mocap_pos[env._chg_mocap, :2] - robot)),
           'log/dist_partner': np.float32(np.linalg.norm(
               env.data.mocap_pos[env._partner_mocap, :2] - robot))})

  def close(self):
    self.env.close()
