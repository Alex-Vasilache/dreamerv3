"""A life for our simulated robot: energy, a charger, active vision.

AFFECT_PLAN.md Stage 2. Everything is our robot (robot_mujoco.py: the fitted
motors, no balance controller, balance learnt from scratch) except the charger
and charging, taken from Tojo's rlSim2Real arena. Selected by
`env.robot.life: True` with `env.robot.sim: True`; config block `robot_life`.

The balance task runs underneath (its reward, scaled by `life_balance`, and
its observations) inside a square of walls `sim_walls` m from the centre.

* Energy E in [0, 1] drains at rest in `life_drain_s` seconds, faster while
  the wheels turn (`life_drain_move` x extra at full speed). E = 0 is death.
* Staying within `life_charger_r` m of the charger (a red puck on the floor),
  slower than `life_still` of full wheel speed, refills E in `life_charge_s`.
  Full, or after `life_charge_max_s` on it, the charger moves elsewhere.
* `life_place_min`: a new charger appears at least this far from the robot.
* `life_move_per_min`: the charger also moves on its own at this rate (the
  rate at which the world changes).
* Reward: life_k * (D(E_prev) - D(E)) with drive D(E) = (1 - E)^2
  (homeostatic, Keramati & Gutkin 2014), + life_death at death. The balance
  task's own reward enters only scaled by `life_balance` (0 by default) and
  by satiety E ** `life_balance_gate`: balancing is a spare-time pleasure,
  worth almost nothing to a hungry robot.

Vision is learnt end to end and active: no detector. The phone's camera `eye`
(70 deg, 15 deg down, on the body) is rendered at `life_render` px every
`life_cam_every` steps. A second action, `gaze` (2,) in [-1, 1], places a
fovea in the frame: `fovea` is the `life_fovea` px crop around the gaze point
at full resolution, `periphery` the whole frame averaged to `life_periph` px.
Observation `life` (3): the gaze point and energy (interoception).
"""

import math

import elements
import mujoco
import numpy as np

from embodied.envs import robot_mujoco

WHEEL_TOP = 5690.0       # phone mm/s at full output in the air


class RobotLife(robot_mujoco.RobotMujoco):

  def __init__(
      self, task, life_s=300.0, life_drain_s=60.0, life_drain_move=1.0,
      life_charge_s=3.0, life_charge_max_s=6.0, life_energy0=0.6,
      life_charger_r=0.10, life_still=0.15, life_death=0.0, life_k=10.0,
      life_balance=0.0, life_balance_gate=2.0, life_posture=0.0,
      life_posture_ok_deg=3.0, life_move_per_min=0.0, life_margin=0.25,
      life_place_min=0.5,
      life_render=96, life_fovea=32, life_periph=32, life_cam_every=2,
      life_vision='split', life_eye=48, life_eye_fovea=8, life_eye_reach=48,
      **kwargs):
    kwargs['episode_s'] = life_s
    kwargs.setdefault('sim_walls', 1.0)
    self._life_xml = True
    super().__init__(task, **kwargs)
    self.dt = 1.0 / self.hz
    self.drain = self.dt / life_drain_s
    self.drain_move = float(life_drain_move)
    self.charge = self.dt / life_charge_s
    self.charge_max = int(round(life_charge_max_s * self.hz))
    self.energy0 = float(life_energy0)
    self.charger_r = float(life_charger_r)
    self.still = float(life_still)
    self.death_r, self.k = float(life_death), float(life_k)
    self.balance_w = float(life_balance)
    self.balance_gate = float(life_balance_gate)
    self.posture = float(life_posture)
    self.posture_ok = math.radians(float(life_posture_ok_deg))
    self.move_p = 1.0 - math.exp(-float(life_move_per_min) * self.dt / 60.0)
    self.margin = float(life_margin)
    self.place_min = float(life_place_min)
    self.half = float(self.walls) or 1.0
    self.render_px = int(life_render)
    self.fovea_px, self.periph_px = int(life_fovea), int(life_periph)
    assert self.render_px % self.periph_px == 0, (life_render, life_periph)
    self.cam_every = max(1, int(life_cam_every))
    # 'split': fovea crop + periphery; 'retina': one gaze-centred image
    # (embodied/envs/retina.py), sharp in the middle, coarse at the edges.
    assert life_vision in ('split', 'retina'), life_vision
    self.vision = life_vision
    if self.vision == 'retina':
      from embodied.envs.retina import Retina
      self.retina = Retina(self.render_px, int(life_eye), int(life_eye_fovea),
                           int(life_eye_reach))
    self._renderer = None
    self._frame = np.zeros((self.render_px,) * 2 + (3,), np.uint8)
    self._mocap = int(self.model.body_mocapid[self.model.body('charger').id])
    self.life_rng = np.random.RandomState(kwargs.get('seed', 0) + 104729)
    self.charger = np.zeros(2)
    self._life_reset()

  # -- spaces ------------------------------------------------------------------

  @property
  def obs_space(self):
    spaces = dict(super().obs_space)
    spaces['life'] = elements.Space(np.float32, (3,))
    if self.vision == 'retina':
      spaces['eye'] = elements.Space(np.uint8, (self.retina.out,) * 2 + (3,))
    else:
      spaces['fovea'] = elements.Space(np.uint8, (self.fovea_px,) * 2 + (3,))
      spaces['periphery'] = elements.Space(
          np.uint8, (self.periph_px,) * 2 + (3,))
    for k in ('energy', 'charging', 'charges', 'moves', 'age_s',
              'dist_charger', 'balance_reward'):
      spaces[f'log/{k}'] = elements.Space(np.float32)
    return spaces

  @property
  def act_space(self):
    spaces = dict(super().act_space)
    spaces['gaze'] = elements.Space(np.float32, (2,), -1.0, 1.0)
    return spaces

  # -- life ----------------------------------------------------------------------

  def _life_reset(self):
    self.energy = self.energy0
    self.age = 0
    self.on_charger = 0
    self.gaze = np.zeros(2)
    self.counts = dict(charges=0, moves=0)
    self._place(count=False)

  def _xy(self):
    return np.array([float(v) for v in self.data.qpos[0:2]])

  def _place(self, count=True):
    """Put the charger somewhere new, at least `life_place_min` m from the
    robot (0: anywhere, so a robot that stays put can still find one)."""
    pos = self._xy()
    lim = self.half - self.margin
    for _ in range(10000):
      xy = self.life_rng.uniform(-lim, lim, 2)
      if np.linalg.norm(xy - pos) >= self.place_min:
        break
    self.charger = xy
    self.on_charger = 0
    self.data.mocap_pos[self._mocap, :2] = xy
    if count:
      self.counts['moves'] += 1

  def _render(self):
    if self._renderer is None:
      self._renderer = mujoco.Renderer(
          self.model, self.render_px, self.render_px)
    self._renderer.update_scene(self.data, camera='eye')
    self._frame = self._renderer.render()

  def _vision(self):
    """(fovea, periphery) from the last frame and the gaze point."""
    n, f = self.render_px, self.fovea_px
    span = (n - f) / 2
    cx = int(round(span + self.gaze[0] * span))
    cy = int(round(span - self.gaze[1] * span))   # gaze y up = image up
    fovea = self._frame[cy:cy + f, cx:cx + f].copy()
    k = n // self.periph_px
    periph = self._frame.reshape(
        self.periph_px, k, self.periph_px, k, 3).mean((1, 3))
    return fovea, periph.astype(np.uint8)

  def step(self, action):
    gaze = action.get('gaze', None)
    action = {k: v for k, v in action.items() if k != 'gaze'}
    if gaze is not None and not action.get('reset', False):
      self.gaze = np.clip(np.asarray(gaze, np.float64), -1.0, 1.0)
    obs = super().step(action)
    if obs['is_first']:
      self._life_reset()
      self._render()
      return self._finish(obs, 0.0)
    self.age += 1
    speed = float(np.abs(self.physics.speed).mean()) / WHEEL_TOP
    e_prev = self.energy
    self.energy -= self.drain * (1.0 + self.drain_move * min(speed, 1.0))
    charging = (np.linalg.norm(self._xy() - self.charger) < self.charger_r
                and speed < self.still)
    if charging:
      self.energy += self.charge
      self.on_charger += 1
      if self.energy >= 1.0 or self.on_charger >= self.charge_max:
        self.counts['charges'] += 1
        self._place()
    else:
      self.on_charger = 0
    if self.move_p and self.life_rng.rand() < self.move_p:
      self._place()
    self.energy = float(np.clip(self.energy, 0.0, 1.0))
    balance = float(obs['reward'])
    reward = self.k * ((1 - e_prev) ** 2 - (1 - self.energy) ** 2)
    # Balancing is a spare-time pleasure: scaled by satiety E ** gate, so a
    # hungry robot gets almost nothing for it.
    reward += self.balance_w * e_prev ** self.balance_gate * balance
    dead = self.energy <= 0.0
    if dead:
      reward += self.death_r
      self._done = True
    obs['is_last'] = bool(obs['is_last'] or dead)
    obs['is_terminal'] = bool(obs['is_terminal'] or dead)
    if self.age % self.cam_every == 0:
      self._render()
    return self._finish(obs, reward, charging, balance)

  def _finish(self, obs, reward, charging=False, balance=0.0):
    obs = dict(obs)
    obs['reward'] = np.float32(reward)
    if self.posture and 'cost' in obs:
      # Posture pain (Alex 11-26): leaning past posture_ok hurts, up to
      # life_posture at the bumper; through the fear critic like impacts.
      th = float(self.theta - self.theta_zero)
      bump = self.bumper_hi if th > 0 else -self.bumper_lo
      lean = (abs(th) - self.posture_ok) / max(bump - self.posture_ok, 1e-3)
      obs['cost'] = np.float32(max(float(obs['cost']),
                                   self.posture * float(np.clip(lean, 0, 1))))
    obs['life'] = np.array([*self.gaze, self.energy], np.float32)
    if self.vision == 'retina':
      obs['eye'] = self.retina(self._frame, self.gaze)
    else:
      obs['fovea'], obs['periphery'] = self._vision()
    f = np.float32
    obs.update({
        'log/energy': f(self.energy), 'log/charging': f(charging),
        'log/charges': f(self.counts['charges']),
        'log/moves': f(self.counts['moves']),
        'log/age_s': f(self.age * self.dt),
        'log/dist_charger': f(np.linalg.norm(self._xy() - self.charger)),
        'log/balance_reward': f(balance)})
    return obs

  def close(self):
    if self._renderer is not None:
      self._renderer.close()
    super().close()
