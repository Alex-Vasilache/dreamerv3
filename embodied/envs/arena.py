"""Several of our robots in one arena, competing or cooperating for chargers.

AFFECT_PLAN.md Stage 2, phases A-C (Alex, 2026-11-25):
  A  `charger: exclusive`, no display -- two robots fight over one charger:
     it charges a robot only while no other robot is on it.
  B  the same plus `display: True` -- each robot sets the colour of its own
     body (action `display`, 3 values -> RGB) and sees the other's in its
     camera. The colour means nothing built in.
  C  `charger: joint` -- two pads side by side; they charge only while every
     pad holds a robot (with `solo` > 0 a lone robot charges at that fraction
     of the rate). Run with and without the display.

Each robot is one env slot (`index % robots`); the robots of a world share
one MuJoCo model, so they collide, push and see each other. One learner
drives all slots (two bodies, one brain). The slots of a world live in the
same process: the training driver must step envs in-process
(`run.driver_parallel False`). The world advances when slot 0 is stepped,
using every slot's previous action: each robot acts one control tick after
it observes, as on the phone (pipelined protocol).

Body, motors and floor follow robot_mujoco.py (fitted gear motors, carpet,
pitch inertia x4, gearbox stiction 0.2 of stall), without the extras used
for sim-to-real (backlash, scrape, tilt lag, slopes, pushes). Each robot
also has a collision shell for its upper body so robots bump into each
other and the walls.

Per robot, as in robot_life.py:
* Energy E drains (`drain_s` at rest, faster when driving); E = 0 is death,
  after which that robot alone starts a new life at a random place.
* Reward 10 (D(E_prev) - D(E)), D(E) = (1 - E)^2, + `death` at death,
  + `alive` per step while alive,
  + `balance` * E^`balance_gate` * upright score (a spare-time pleasure).
* Impact pain ('cost', the change of tilt rate in one step; robot.py
  impact_pain): collisions hurt through the fear critic, not the reward.
  With `posture` > 0, leaning past `posture_ok_deg` hurts too, up to
  `posture` at the bumper.
* Senses: wheels, tilt and tilt rate (normalised as the robot env does),
  `life` (gaze x, y, energy), foveated vision (`fovea`, `periphery`) of the
  body camera with the `gaze` action. Nothing tells a robot where the
  charger or the other robot is.
"""

import math
import os
import weakref

import elements
import embodied
import mujoco
import numpy as np

from embodied.envs import robot as robot_env
from embodied.envs import robot_mujoco as rm

WHEEL_TOP = 5690.0
CARPET = dict(rolling=0.00432, contact_tc=0.0162, bumper_friction=0.357,
              drag=3.99, rolling_static=0.0194, noslip=20)
BUMPER_LO, BUMPER_HI = -0.120, 0.161      # rad, as env.robot defaults
# Robot bodies (env.arena.body). v1: the original chassis. v2 (Alex 12-02,
# Tojo's rl-sim2real 57e813fa xml_generator): the bottom part (47 g) removed,
# so the body clears the floor much longer: front contact at +0.330 rad, tail
# at -0.270 rad (measured on the real robot), body+phone 0.467 kg, CoM 33.6 mm
# above the axle, inertias 3.97e-4 / 5.68e-4 / 2.54e-4 kg m^2 (x4 here, the
# fitted pitch-inertia factor of this sim, as for v1).
BODIES = {
    'v1': dict(lo=-0.120, hi=0.161, mass=0.514, com_z=0.028,
               inertia=(0.002592, 0.003036, 0.00148)),
    'v2': dict(lo=-0.270, hi=0.330, mass=0.467, com_z=0.0336,
               inertia=(4 * 3.97e-4, 4 * 5.68e-4, 4 * 2.54e-4)),
}
THETA_LO, THETA_HI, THETA_SIGMA = -0.122, 0.182, 0.05

_WORLDS = {}
FACE_W, FACE_H = 64, 128
FACE_GRID = os.path.expanduser('~/.cache/robot_face_grid')
_FACE_TEX = {}


def face_texture(v, a, d, p=0.0, grid=FACE_GRID):
  """The robot's face (renders of tools/robot/face/face.html, named
  v{P}_a{a}_d{D}_p{pain}.png) nearest to (v, a, d, p), laid out on a
  portrait phone screen: the eyes in the upper middle, black around."""
  if not _FACE_TEX:
    from PIL import Image
    for fn in os.listdir(grid):
      if not fn.endswith('.png'):
        continue
      parts = {x[0]: float(x[1:]) for x in fn[:-4].split('_')}
      im = Image.open(os.path.join(grid, fn)).convert('RGB')
      im = im.crop((40, 40, 440, 260)).resize((FACE_W, 35), Image.BILINEAR)
      tex = np.zeros((FACE_H, FACE_W, 3), np.uint8)
      tex[30:65] = np.asarray(im)
      _FACE_TEX[tuple(parts[c] for c in 'vadp')] = tex
  keys = np.array(list(_FACE_TEX))
  q = np.array([v, a, d, 0.8 if p > 0.35 else 0.0])
  j = int(np.argmin((((keys - q) * [1, 1.5, 1, 3]) ** 2).sum(1)))
  return _FACE_TEX[tuple(keys[j])]


# Where the drawn eyes sit and where the eye camera is, in the robot body
# frame (x = wheel axis, y = forward, z = up). The eyes are drawn in the upper
# middle of the screen (texture rows 30-65 of 128 on a 0.124 m screen), ~4 cm
# below and ~1.5 cm behind the camera.
EYE_POS = np.array([0.0, 0.0198, 0.006 + 0.124 * (1 - 47.5 / FACE_H)])
CAM_POS, CAM_PITCH, CAM_HALF_FOV = np.array([0.0, 0.035, 0.12]), math.radians(15), math.radians(35)
EYE_SHIFT_PX = (18, 16)           # max eye shift (x, y) in texture pixels


def gaze_eye_shift(gaze, far=2.0, half_fov=CAM_HALF_FOV):
  """Texture shift (dx, dy) that makes the drawn eyes look at what the
  camera's gaze point looks at. The target is where the gaze ray meets the
  floor (at most `far` m away); the direction is taken from the drawn eyes,
  not from the camera, so the parallax between them is corrected (e.g. a far
  point straight ahead makes the eyes look slightly up). dx > 0: toward the
  robot's left; dy > 0: up."""
  gx, gy = float(gaze[0]), float(gaze[1])
  yaw = -math.atan(gx * math.tan(half_fov))               # left positive
  down = CAM_PITCH - math.atan(gy * math.tan(half_fov))
  r = far if down <= 0.02 else min(far, CAM_POS[2] / math.tan(down))
  z = max(0.0, CAM_POS[2] - r * math.tan(down))
  t = CAM_POS + np.array([-r * math.sin(yaw), r * math.cos(yaw), 0.0])
  t[2] = z
  v = t - EYE_POS
  h = math.atan2(-v[0], v[1])                              # left positive
  e = math.atan2(v[2], math.hypot(v[0], v[1]))             # up positive
  sx = float(np.clip(h / CAM_HALF_FOV, -1, 1)) * EYE_SHIFT_PX[0]
  sy = float(np.clip(e / CAM_HALF_FOV, -1, 1)) * EYE_SHIFT_PX[1]
  return int(round(sx)), int(round(sy))


class Oculomotor:
  """Saccade/fixation dynamics for the robot's gaze (Alex 12-01: the gaze
  should move like a biological eye in the simulation itself, not only in
  the drawing). The gaze action sets a target; the eye holds a fixation and
  jumps to the target when it is more than `thresh` away and the refractory
  time has passed. A saccade follows a minimum-jerk profile with duration
  from the main sequence, ~21 ms + 2.2 ms/deg (Bahill, Clark & Stark 1975);
  saccades rarely follow each other within ~150-200 ms (Carpenter 1988).
  Positions are gaze coordinates after gaze_scale; deg_per_unit converts
  them to visual angle.

  natural=True (Alex 12-02: the fixed refractory made saccades metronomic):
  - the wait after each saccade is drawn from a gamma distribution (shape
    4, mean refr_mean_s 0.25 s), so intersaccadic intervals vary as in free
    viewing (~150-600 ms);
  - fixational eye movements during a fixation (Martinez-Conde, Macknik &
    Hubel 2004 Nat Rev Neurosci; Engbert & Kliegl 2003 Vision Res):
    microsaccades as a Poisson process (micro_rate 1.5/s), each a fast
    ~0.2-0.6 deg jump that corrects part of the remaining error to the
    target plus noise (so small target changes below thresh are tracked),
    and a slow random-walk drift (drift_deg_s ~0.2 deg/s)."""

  def __init__(self, dt, thresh=0.06, refractory_s=0.2, drift_s=0.0,
               deg_per_unit=35.0, natural=False, refr_mean_s=0.25,
               micro_rate=1.5, micro_deg=0.4, drift_deg_s=0.2, seed=0,
               big_deg=0.0, big_refractory_s=0.2):
    self.dt, self.thresh, self.refr = float(dt), float(thresh), float(refractory_s)
    self.a_drift = min(1.0, dt / float(drift_s)) if drift_s else 0.0
    self.deg = float(deg_per_unit)
    self.natural, self.refr_mean = bool(natural), float(refr_mean_s)
    self.micro_p = float(micro_rate) * self.dt
    self.micro_u = float(micro_deg) / self.deg
    self.drift_u = float(drift_deg_s) / self.deg * math.sqrt(self.dt)
    self.rng = np.random.default_rng(seed)
    # big_deg > 0 (Alex 12-02, option 2): jumps larger than big_deg degrees
    # also need big_refractory_s since the last large jump; smaller jumps
    # (microsaccades) only the general refractory time.
    self.big_u = float(big_deg) / self.deg if big_deg else 0.0
    self.big_refr = float(big_refractory_s)
    self.reset()

  def reset(self, pos=(0.0, 0.0)):
    self.eye = np.array(pos, np.float64)
    self.t, self.last, self.sac = 0.0, -1e9, None
    self.last_big = -1e9
    self.wait = self.refr

  def _jump(self, target):
    amp = float(np.linalg.norm(target - self.eye)) * self.deg
    dur = max(self.dt, (21.0 + 2.2 * amp) / 1000.0)
    self.sac = (self.eye.copy(), np.asarray(target, np.float64).copy(), self.t, dur)

  def step(self, target):
    target = np.asarray(target, np.float64)
    self.t += self.dt
    if self.sac is not None:
      p0, p1, t0, dur = self.sac
      s = min(1.0, (self.t - t0) / dur)
      self.eye = p0 + (p1 - p0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
      if s >= 1.0:
        self.sac = None
    elif (np.abs(target - self.eye).max() > self.thresh
          and self.t - self.last >= self.wait
          and (not self.big_u or np.linalg.norm(target - self.eye) <= self.big_u
               or self.t - self.last_big >= self.big_refr)):
      if self.big_u and np.linalg.norm(target - self.eye) > self.big_u:
        self.last_big = self.t
      self._jump(target)
      self.last = self.t
      if self.natural:
        self.wait = float(self.rng.gamma(4.0, self.refr_mean / 4.0))
    elif self.natural:
      if self.rng.random() < self.micro_p:
        err = target - self.eye
        step = 0.6 * err + self.rng.normal(0, 0.5 * self.micro_u, 2)
        n = np.linalg.norm(step)
        if n > self.micro_u * 1.5:
          step *= self.micro_u * 1.5 / n
        self._jump(self.eye + step)
      else:
        self.eye = self.eye + self.rng.normal(0, self.drift_u, 2)
    else:
      self.eye = self.eye + self.a_drift * (target - self.eye)
    return self.eye.copy()


def shift_texture(tex, dx, dy):
  """Move the drawn eyes by (dx, dy) pixels (black fill). Texture rows run
  top to bottom and columns left to right as seen by someone facing the
  screen; the robot's left is that viewer's right."""
  if not dx and not dy:
    return tex
  out = np.zeros_like(tex)
  H, W = tex.shape[:2]
  # Checked by render (11-27, tools: eye centroid in the other robot's
  # camera): robot's left = viewer's right = +col; up = -row.
  cx, cy = int(dx), -int(dy)
  ys, yd = (slice(0, H - cy), slice(cy, H)) if cy >= 0 else (slice(-cy, H), slice(0, H + cy))
  xs, xd = (slice(0, W - cx), slice(cx, W)) if cx >= 0 else (slice(-cx, W), slice(0, W + cx))
  out[yd, xd] = tex[ys, xs]
  return out


def set_faces(faces):
  """Set each robot's face from its feelings: faces[i] = (P, A, D, pain)
  for driver env i (world i // robots, slot i % robots)."""
  for (seed, w), world in list(_WORLDS.items()):
    if not world.faces:
      continue
    for k in range(world.n):
      i = w * world.n + k
      if i < len(faces) and faces[i] is not None:
        world.face_pad[k] = faces[i]
        if world.voice_mode == 'readout':
          # faces carry the display arousal face_a = 0.45 + 0.5 A; the voice
          # needs A itself (bug until 12-02: calm robots called ~95% of the
          # time, pitched high).
          v, fa, dd, pn = faces[i]
          world.voice[k] = voice_from_pad(v, (fa - 0.45) / 0.5, dd, pn, who=k)

# -- voice and hearing (Alex 11-27: directional sound, emotion in the voice,
# an animal-like source-filter "throat") ---------------------------------------
# A call is 4 numbers, the parameters of a source-filter voice (Fant 1960;
# Fitch 2000, Taylor & Reby 2010 for mammal calls): amplitude (0..1, costs
# energy), f0 = the glottal source's pitch (vocal-fold tension), contour =
# rising vs falling pitch, tract = vocal-tract length, which sets the formant
# spacing (longer tract = lower formants = sounds bigger; animals lower the
# larynx to do this). Each robot hears the other with two ears (left and right
# cardioid mics on the phone): the level at each ear falls with distance and
# with the angle away from that ear, so direction comes from the level
# difference; f0, contour and tract are heard weighted by audibility.
# ears='mono' (default since 11-30, Alex: like a real phone, whose 2-3 small
# omnidirectional mics ~15 cm apart give no useful level difference): one
# omni level that falls with distance, written to both level slots, so no
# direction; ears='stereo' keeps the two cardioid ears.
# tools/voice_synth.py turns recorded calls into audio for videos.
VOICE_DIM = 4      # amp, f0, contour, tract
HEAR_DIM = 5       # level left, level right, f0, contour, tract (of what is heard)


# Each robot has its own voice so a listener can tell them apart (Alex 12-02):
# a fixed offset of base pitch and vocal-tract length per robot, as individual
# animals differ in size (Fitch 2000; Taylor & Reby 2010). Robot 1 lower and
# bigger, robot 2 higher and smaller.
VOICE_ID = ((-0.25, 0.35), (0.25, -0.35))   # (f0 offset, tract offset) per robot


def voice_from_pad(p, a, d, pain=0.0, who=None):
  """Readout voice from feelings: arousal -> louder, higher, faster calls;
  valence -> rising vs falling contour; dominance -> longer tract and lower
  pitch (Ohala's frequency code); pain -> loud, high.
  Loudness (Alex 12-02, option b): soft, so a calm robot still calls quietly,
  amp = 0.3 + 0.55 A (+ 0.6 pain); it falls silent only below A ~ -0.33
  (synth gate 0.12). who: robot index for its voice identity (VOICE_ID)."""
  amp = float(np.clip(0.3 + 0.55 * a + 0.6 * pain, 0, 1))
  f0 = float(np.clip(0.8 * a - 0.4 * d + 0.5 * pain, -1, 1))
  tract = float(np.clip(d, -1, 1))
  if who is not None:
    df, dt = VOICE_ID[int(who) % len(VOICE_ID)]
    f0, tract = f0 + df, tract + dt
  return np.array([amp, f0, float(np.clip(p, -1, 1)), tract])


def hear(listener_xy, listener_yaw, srcs, ref=0.3, ears='mono'):
  """What a robot hears: srcs = [(xy, voice)]. Returns HEAR_DIM floats."""
  out = np.zeros(HEAR_DIM)
  tot = 0.0
  for xy, v in srcs:
    amp = float(v[0])
    if amp <= 0:
      continue
    dx, dy = xy[0] - listener_xy[0], xy[1] - listener_xy[1]
    dist = max(math.hypot(dx, dy), 0.05)
    rel = math.atan2(-dx, dy) - listener_yaw          # left positive
    g = amp * min(1.0, ref / dist)
    if ears == 'stereo':
      left = g * 0.5 * (1 + math.cos(rel - math.pi / 2))
      right = g * 0.5 * (1 + math.cos(rel + math.pi / 2))
    else:
      left = right = 0.5 * g
    out[0] += left
    out[1] += right
    out[2:] += (left + right) * np.asarray(v[1:], np.float64)
    tot += left + right
  if tot > 0:
    out[2:] /= tot
    out[2:] *= min(1.0, tot)       # faint calls carry little information
  return out


IDS_RGB = [(0.12, 0.12, 0.12), (0.0, 0.45, 0.70)]


def _robot_xml(k, x, y, bb, bf, armature, floor, vis=None, faces=False,
               cam_fov=70.0, body='v2'):
  """One robot. `vis` (an RGB phone colour) draws it with the real meshes
  for videos and hides the physics shapes; joints are unchanged, so a
  recorded qpos replays on either model."""
  B = BODIES[body]
  zb = rm._bumper_z(rm.BACK_ARM, bb)
  zf = rm._bumper_z(rm.FRONT_ARM, bf)
  ghost = 'density="0" contype="0" conaffinity="0"'
  a = math.radians(15)
  hide = (lambda rgba: 'rgba="0 0 0 0"') if vis is not None else (
      lambda rgba: f'rgba="{rgba}"')

  def mesh(name, rgba):
    if vis is None:
      return ''
    _, pos, euler = rm.MESHES[name]
    return (f'<geom type="mesh" mesh="{name}" pos="{pos}" euler="{euler}" '
            f'rgba="{rgba}" {ghost}/>')
  # The phone's screen faces forward (the robot drives screen-first); with
  # faces it shows the robot's face (a texture set from its P, A, D).
  # (A box maps a 2D texture by its local x, y: rotate so the big face,
  # local z, points forward.)
  screen = (f'<geom name="r{k}_screen" type="box" pos="0 0.0198 0.068" '
            f'euler="-90 0 0" size="0.030 0.062 0.0004" material="face{k}" '
            f'{ghost}/>'
            if faces else '')
  wheel = lambda side, xw: f"""
      <body name="r{k}_{side}" pos="{xw} 0 0">
        <joint name="r{k}_{side}" type="hinge" axis="1 0 0" armature="{armature}"
               damping="1e-5" frictionloss="0.001"/>
        <geom type="cylinder" size="{rm.WHEEL_R} 0.0084" euler="0 90 0"
              condim="6" friction="1.0 0.005 {floor['rolling']}"
              solref="{floor['contact_tc']} 1" {hide('.15 .15 .15 1')}/>
        {mesh('spr_wheel_' + side, '.15 .15 .15 1')}
        <inertial pos="0 0 0" mass="0.035" diaginertia="3.54e-05 1.85e-05 1.85e-05"/>
      </body>"""
  return f"""
    <body name="r{k}" pos="{x} {y} {rm.WHEEL_R}">
      <freejoint name="r{k}"/>
      <inertial pos="0 0 {B['com_z']}" mass="{B['mass']}" diaginertia="{B['inertia'][0]:.6g} {B['inertia'][1]:.6g} {B['inertia'][2]:.6g}"/>
      <geom name="r{k}_shell" type="box" size="0.042 0.03 0.08" pos="0 0 0.075"
            density="0" contype="2" conaffinity="2" friction="0.3 0.005 0.0001"
            {hide('.5 .5 .52 1')}/>
      <geom name="r{k}_chassis" type="box" size="0.042 0.075 0.006" pos="0 0 -0.025"
            {hide('.85 .85 .85 1')} {ghost}/>
      {mesh('spr_body', '.85 .85 .85 1')}
      {mesh('spr_phone', (' '.join(f'{c:.3f}' for c in vis) + ' 1') if vis is not None else '')}
      <geom name="r{k}_bumper_back" type="capsule" size="{rm.CAPSULE_R}"
            fromto="-0.03 {-rm.BACK_ARM} {zb} 0.03 {-rm.BACK_ARM} {zb}"
            density="0" friction="{floor['bumper_friction']} 0.005 0.0001" {hide('.9 .3 .2 1')}/>
      <geom name="r{k}_bumper_front" type="capsule" size="{rm.CAPSULE_R}"
            fromto="-0.03 {rm.FRONT_ARM} {zf} 0.03 {rm.FRONT_ARM} {zf}"
            density="0" friction="{floor['bumper_friction']} 0.005 0.0001" {hide('.9 .3 .2 1')}/>
      {screen}
      <camera name="r{k}_eye" pos="0 0.035 0.12"
              xyaxes="1 0 0 0 {math.sin(a):.4f} {math.cos(a):.4f}" fovy="{cam_fov:g}"/>
      {wheel('left', -rm.HALF_TRACK)}
      {wheel('right', rm.HALF_TRACK)}
    </body>"""


def world_xml(robots, half, pads, floor, armature, vis=None, meshdir=None,
              video=True, faces=False, cam_fov=70.0, body='v2'):
  """The arena. `vis` (one RGB per robot) and `meshdir` make the video
  model: real meshes, shadows, a sky; same joints and bodies."""
  ghost = 'contype="0" conaffinity="0"'
  w = 0.01
  walls = ''.join(
      f'<geom type="box" pos="{x} {y} 0.06" size="{sx} {sy} 0.06" '
      f'rgba=".55 .5 .45 1" contype="3" conaffinity="3" friction="0.5 0.005 0.0001"/>'
      for x, y, sx, sy in [(0, half + w, half + w, w), (0, -half - w, half + w, w),
                           (half + w, 0, w, half + w), (-half - w, 0, w, half + w)])
  n = int(round(2 * half / 0.5))
  tiles = ''.join(
      f'<geom type="box" size="0.25 0.25 0.0005" pos="{-half + 0.25 + 0.5 * i} '
      f'{-half + 0.25 + 0.5 * j} 0.0005" '
      f'rgba="{".72 .74 .70" if (i + j) % 2 else ".86 .87 .85"} 1" {ghost}/>'
      for i in range(n) for j in range(n))
  padxml = ''.join(
      f'<body name="pad{i}" mocap="true" pos="0 0 0.004">'
      f'<geom type="cylinder" size="0.05 0.004" rgba=".85 .1 .1 1" {ghost}/></body>'
      for i in range(pads))
  bodies = ''.join(_robot_xml(k, 0.3 * k, 0, -BODIES[body]['lo'], BODIES[body]['hi'],
                              armature, floor, None if vis is None else vis[k], faces,
                              cam_fov, body)
                   for k in range(robots))
  face_assets = ''.join(
      f'<texture name="face{k}" type="2d" builtin="flat" width="{FACE_W}" '
      f'height="{FACE_H}" rgb1="0 0 0"/>'
      f'<material name="face{k}" texture="face{k}" emission="0.7" '
      f'specular="0" shininess="0"/>' for k in range(robots)) if faces else ''
  head = ''
  if vis is not None:
    assets = ''.join(
        f'<mesh name="{name}" file="{meshdir}/{file}" scale=".001 .001 .001"/>'
        for name, (file, _, _) in rm.MESHES.items())
    light = ('<headlight ambient=".12 .12 .12" diffuse=".12 .12 .12" '
             'specular="0 0 0"/>' if video else '')
    head = f"""
  <visual><global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    {light}
  </visual>
  <asset>{assets}{face_assets}
    <texture name="sky" type="skybox" builtin="gradient" rgb1="1 1 1"
             rgb2=".85 .88 .9" width="64" height="64"/>
  </asset>"""
  if vis is None and faces:
    head = f'<asset>{face_assets}</asset>'
  acts = ''.join(
      f'<general name="r{k}_{s}" joint="r{k}_{s}" gainprm="1" biastype="affine" '
      f'biasprm="0 0 0"/>' for k in range(robots) for s in ('right', 'left'))
  return f"""
<mujoco model="arena">
  <option timestep="0.002" integrator="implicitfast"/>{head}
  <worldbody>
    <light name="sun" directional="true" pos="0 0 3" dir="0.2 0.3 -1"
           diffuse=".55 .55 .55" ambient=".25 .25 .25"
           castshadow="{'true' if vis is not None and video else 'false'}"/>
    <geom name="floor" type="plane" size="50 50 0.1" rgba=".8 .8 .8 1"
          friction="0.01 0 0"/>
    {walls}{tiles}{padxml}{bodies}
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>"""


class World:
  """The shared physics of one arena and the robots' lives in it."""

  def __init__(self, robots, cfg, seed):
    self.n = int(robots)
    self.cfg = cfg
    self.rng = np.random.RandomState(seed)
    self.joint = cfg['charger'] == 'joint'
    self.pads = 2 if self.joint else 1
    self.floor = dict(CARPET)
    # meshes: draw the robots with the real (simplified) meshes in the
    # robots' own cameras too, not the physics shapes. A directory of STLs
    # (tools/robot/dev/fetch_spr_meshes.sh, simplified to ~3-12k faces).
    meshdir = os.path.expanduser(cfg.get('meshes', '') or '')
    vis = [IDS_RGB[k % len(IDS_RGB)] for k in range(self.n)] if meshdir else None
    self.faces = bool(cfg.get('faces', False))
    self.body = cfg.get('body', 'v2') or 'v2'
    self.bump_lo, self.bump_hi = BODIES[self.body]['lo'], BODIES[self.body]['hi']
    xml = world_xml(self.n, cfg['half'], self.pads, self.floor, 4.16e-4,
                    vis=vis, meshdir=meshdir or None, video=False,
                    faces=self.faces, cam_fov=float(cfg.get('cam_fov', 70.0)),
                    body=self.body)
    self.model = mujoco.MjModel.from_xml_string(xml)
    self.data = mujoco.MjData(self.model)
    m = self.model
    m.opt.noslip_iterations = int(self.floor['noslip'])
    self.stall, self.omega_max = 0.0884, 11.61
    self.stick, self.slide = 0.2 * self.stall, 0.098 * self.stall
    self.hz = float(cfg['hz'])
    self.substeps = max(1, int(round(1.0 / self.hz / 0.002)))
    self.bot = []
    for k in range(self.n):
      body = m.body(f'r{k}').id
      jnt = m.joint(f'r{k}').id
      wheels = [m.joint(f'r{k}_{s}').id for s in ('right', 'left')]
      self.bot.append(dict(
          body=body, qpos=int(m.jnt_qposadr[jnt]), qvel=int(m.jnt_dofadr[jnt]),
          dofs=[int(m.jnt_dofadr[j]) for j in wheels],
          wbodies=[m.body(f'r{k}_{s}').id for s in ('right', 'left')],
          wgeoms=[next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(
              f'r{k}_{s}').id and m.geom_contype[g]) for s in ('right', 'left')],
          acts=[m.actuator(f'r{k}_{s}').id for s in ('right', 'left')],
          shell=m.geom(f'r{k}_shell').id, cam=f'r{k}_eye',
          phone=[g for g in range(m.ngeom) if m.geom_bodyid[g] == body
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and m.mesh(m.geom_dataid[g]).name == 'spr_phone']))
      for a in self.bot[k]['acts']:
        m.actuator_gainprm[a, 0] = self.stall
        m.actuator_biasprm[a, 2] = -self.stall / self.omega_max
    self.pad_mocap = [int(m.body_mocapid[m.body(f'pad{i}').id])
                      for i in range(self.pads)]
    self.face_pad = [(0.0, 0.45, 0.0, 0.0)] * self.n
    self._face_shown = [None] * self.n
    self.face_gaze = [np.zeros(2) for _ in range(self.n)]
    self.voice_mode = str(cfg.get('voice', '') or '')
    self.voice = [np.zeros(VOICE_DIM) for _ in range(self.n)]
    self.ears = str(cfg.get('ears', 'mono') or 'mono')
    self.eyes_follow_gaze = bool(cfg.get('eyes_follow_gaze', True))
    self.face_tex = ([m.texture(f'face{k}').id for k in range(self.n)]
                     if self.faces else [])
    self._vel = np.zeros(6)
    self.render_px = int(cfg['render'])
    self._renderer = None
    # Per-robot state.
    z = lambda v=0.0: [v] * self.n
    self.pending, self.applied = z(np.zeros(2)), z(np.zeros(2))
    self.requested = [np.zeros(2) for _ in range(self.n)]
    self.energy, self.age, self.on_pad = z(cfg['energy0']), z(0), z(0)
    self.prev_rate = z(None)
    self.charges, self.deaths = z(0), z(0)
    self.display = [np.array([0.5, 0.5, 0.52]) for _ in range(self.n)]
    self.frames = [np.zeros((self.render_px,) * 2 + (3,), np.uint8)
                   for _ in range(self.n)]
    self.out = [None] * self.n
    self.slots = weakref.WeakValueDictionary()
    self.t = 0
    for k in range(self.n):
      self._spawn(k)
    self.pads_xy = [np.zeros(2) for _ in range(self.pads)]
    self._place_pads()
    mujoco.mj_forward(m, self.data)

  # -- geometry --------------------------------------------------------------

  def xy(self, k):
    q = self.bot[k]['qpos']
    return np.array(self.data.qpos[q:q + 2])

  def yaw(self, k):
    q = self.bot[k]['qpos']
    w, x, y, z = self.data.qpos[q + 3:q + 7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

  def theta(self, k):
    q = self.bot[k]['qpos']
    w, x, y, z = self.data.qpos[q + 3:q + 7]
    return -math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))

  def omega(self, k):
    return -float(self.data.qvel[self.bot[k]['qvel'] + 3])

  def speed(self, k):
    return np.array([self.data.qvel[d] for d in self.bot[k]['dofs']]) * 548.0

  def _free_spot(self, avoid, gap):
    lim = self.cfg['half'] - 0.25
    for _ in range(10000):
      xy = self.rng.uniform(-lim, lim, 2)
      if all(np.linalg.norm(xy - a) >= gap for a in avoid):
        return xy
    return xy

  def _spawn(self, k):
    others = [self.xy(j) for j in range(self.n) if j != k]
    xy = self._free_spot(others, 0.4)
    yaw = self.rng.uniform(0, 2 * math.pi)
    pitch = -(self.bump_hi if self.rng.rand() < 0.5 else self.bump_lo)
    if self.cfg.get('spawn', 'bumper') == 'upright':
      # Start each life standing (12-04 test): with the wide v2 bumper the
      # robot otherwise first has to discover a full-drive stand-up.
      pitch = 0.0
    q, v = self.bot[k]['qpos'], self.bot[k]['qvel']
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    self.data.qpos[q:q + 3] = (xy[0], xy[1], rm.WHEEL_R)
    self.data.qpos[q + 3:q + 7] = (cy * cp, cy * sp, sy * sp, sy * cp)
    self.data.qvel[v:v + 6] = 0.0
    for d in self.bot[k]['dofs']:
      self.data.qvel[d] = 0.0
    self.energy[k] = float(self.cfg['energy0'])
    self.age[k] = 0
    self.on_pad[k] = 0
    self.prev_rate[k] = None
    self.pending[k] = np.zeros(2)
    self.applied[k] = np.zeros(2)
    self.charges[k] = 0
    mujoco.mj_forward(self.model, self.data)

  def _place_pads(self):
    robots = [self.xy(k) for k in range(self.n)]
    if self.joint:
      c = self._free_spot(robots, self.cfg['place_min'] + 0.2)
      ang = self.rng.uniform(0, math.pi)
      d = 0.5 * self.cfg['pad_gap'] * np.array([math.cos(ang), math.sin(ang)])
      self.pads_xy = [c - d, c + d]
    else:
      self.pads_xy = [self._free_spot(robots, self.cfg['place_min'])]
    for i, xy in enumerate(self.pads_xy):
      self.data.mocap_pos[self.pad_mocap[i], :2] = xy

  # -- dynamics --------------------------------------------------------------

  def _physics(self):
    m, d = self.model, self.data
    sent = []
    for k in range(self.n):
      speed = self.speed(k)
      out = []
      for i, u in enumerate(np.clip(self.applied[k], -1.0, 1.0)):
        o, self.requested[k][i] = rm.phone_output(
            u, speed[i], self.requested[k][i])
        out.append(o)
      sent.append(out)
    for _ in range(self.substeps):
      d.qfrc_applied[:] = 0.0
      for k, b in enumerate(self.bot):
        for u, dof, act in zip(sent[k], b['dofs'], b['acts']):
          w = float(d.qvel[dof])
          d.ctrl[act] = -u
          m.dof_frictionloss[dof] = self.stick if abs(w) < 0.05 else self.slide
        for wb in b['wbodies']:
          mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, wb,
                                   self._vel, 0)
          force = -0.5 * self.floor['drag'] * np.array(
              [self._vel[3], self._vel[4], 0.0])
          point = d.xpos[wb] - np.array([0.0, 0.0, rm.WHEEL_R])
          mujoco.mj_applyFT(m, d, force, np.zeros(3), point, wb,
                            d.qfrc_applied)
        pitchrate = float(d.qvel[b['qvel'] + 3])
        for dof, geom in zip(b['dofs'], b['wgeoms']):
          spin = abs(float(d.qvel[dof]) + pitchrate)
          m.geom_friction[geom, 2] = (self.floor['rolling_static'] if spin < 0.3
                                      else self.floor['rolling'])
      mujoco.mj_step(m, d)

  def _render(self, k):
    if self._renderer is None:
      self._renderer = mujoco.Renderer(self.model, self.render_px,
                                       self.render_px)
    if self.faces:
      self._upload_faces()
    self._renderer.update_scene(self.data, camera=self.bot[k]['cam'])
    self.frames[k] = self._renderer.render()

  def _upload_faces(self):
    m = self.model
    for k, tid in enumerate(self.face_tex):
      tex = face_texture(*self.face_pad[k], grid=self.cfg.get('face_grid')
                         or FACE_GRID)
      shift = (gaze_eye_shift(self.face_gaze[k], half_fov=math.radians(
          float(self.cfg.get('cam_fov', 70.0)) / 2))
               if self.eyes_follow_gaze else (0, 0))
      if self._face_shown[k] == (id(tex), shift):
        continue
      key = (id(tex), shift)
      tex = shift_texture(tex, *shift)
      adr = m.tex_adr[tid]
      m.tex_data[adr:adr + tex.size] = tex[::-1, ::-1].reshape(-1)
      mujoco.mjr_uploadTexture(m, self._renderer._mjr_context, tid)
      self._face_shown[k] = key

  def advance(self):
    """One control tick for every robot."""
    cfg = self.cfg
    for k in range(self.n):
      self.applied[k] = self.pending[k]
      if cfg['display']:
        self.model.geom_rgba[self.bot[k]['shell'], :3] = self.display[k]
        for g in self.bot[k]['phone']:
          self.model.geom_rgba[g, :3] = self.display[k]
    self._physics()
    self.t += 1
    dt = 1.0 / self.hz
    on = []
    for k in range(self.n):
      speed = float(np.abs(self.speed(k)).mean()) / WHEEL_TOP
      near = [np.linalg.norm(self.xy(k) - p) < cfg['charger_r']
              for p in self.pads_xy]
      ok = speed < cfg['still']
      # Charge only upright (Alex 12-03, v2 body): the pad charges only while
      # |tilt| is within charge_upright_frac of that side's bumper angle, so
      # feeding needs standing, not lying on the bumper. 0 = off.
      if cfg.get('charge_upright_frac', 0.0):
        th = self.theta(k)
        bump = self.bump_hi if th > 0 else -self.bump_lo
        ok = ok and abs(th) < cfg['charge_upright_frac'] * bump
      on.append((any(near), int(np.argmax(near)), ok))
    rate = np.zeros(self.n)
    if self.joint:
      filled = {i for k in range(self.n) if on[k][0] and on[k][2]
                for i in [on[k][1]]}
      full = len(filled) == self.pads
      for k in range(self.n):
        if on[k][0] and on[k][2]:
          rate[k] = 1.0 if full else cfg['solo']
    else:
      occupants = [k for k in range(self.n) if on[k][0]]
      for k in occupants:
        if on[k][2] and len(occupants) == 1:
          rate[k] = 1.0
    results = []
    move = False
    for k in range(self.n):
      speed = float(np.abs(self.speed(k)).mean()) / WHEEL_TOP
      e0 = self.energy[k]
      e = e0 - dt / cfg['drain_s'] * (1.0 + min(speed, 1.0))
      if self.voice_mode == 'action':
        # Calling costs energy: at full amplitude, voice_cost x the base drain.
        # Only when the agent chooses its calls; a readout voice is display
        # only and must not change the robot's energy (Alex, 11-30).
        e -= dt / cfg['drain_s'] * cfg.get('voice_cost', 0.5) * float(self.voice[k][0])
      e += rate[k] * dt / cfg['charge_s']
      if rate[k] > 0:
        self.on_pad[k] += 1
        if e >= 1.0 or self.on_pad[k] >= cfg['charge_max_s'] * self.hz:
          self.charges[k] += 1
          self.on_pad[k] = 0
          move = move or not self.joint or all(
              self.energy[j] >= 0.99 or rate[j] == 0 for j in range(self.n))
      else:
        self.on_pad[k] = 0
      e = float(np.clip(e, 0.0, 1.0))
      self.energy[k] = e
      self.age[k] += 1
      th, w = self.theta(k), self.omega(k)
      # Body-aware (12-03): scale by this body's bumper angles (v1 ~= THETA_LO/HI).
      reach = self.bump_hi if th > 0 else abs(self.bump_lo)
      upright = 0.5 * (1 - min(1.0, abs(th) / reach)) + 0.5 * math.exp(
          -(th / THETA_SIGMA) ** 2)
      reward = cfg['k'] * ((1 - e0) ** 2 - (1 - e) ** 2)
      reward += cfg['balance'] * e0 ** cfg['balance_gate'] * upright
      pain, impact = robot_env.impact_pain(w, self.prev_rate[k], 1.0, 3.0)
      # Posture pain (Alex 11-26): leaning past `posture_ok` hurts, rising
      # to `posture` at the bumper, so staying upright is worth learning
      # without a balance reward. Through the fear critic, like impacts.
      if cfg.get('posture', 0.0):
        bump = self.bump_hi if th > 0 else -self.bump_lo
        lean = (abs(th) - cfg['posture_ok']) / max(bump - cfg['posture_ok'], 1e-3)
        pain = max(pain, cfg['posture'] * float(np.clip(lean, 0.0, 1.0)))
      # Tilt and impact as negative reward (Alex 12-01: no fear critic; any
      # negative goes into the one reward and value). Tilt: 0 inside
      # +-posture_ok, rising to -posture_reward per step on a bumper.
      # Impact: -impact_reward per step at full impact pain.
      bump = self.bump_hi if th > 0 else -self.bump_lo
      # Tolerated band = posture_ok_frac of each bumper angle (Alex 12-01;
      # the bumpers are asymmetric: +9.2 / -6.9 deg); else +-posture_ok.
      ok = (cfg['posture_ok_frac'] * bump if cfg.get('posture_ok_frac', 0.0)
            else cfg['posture_ok'])
      lean = float(np.clip((abs(th) - ok) / max(bump - ok, 1e-3), 0.0, 1.0))
      ipain = robot_env.impact_pain(w, self.prev_rate[k], 1.0, 3.0)[0]
      r_energy = reward
      r_tilt = -cfg.get('posture_reward', 0.0) * lean
      r_impact = -cfg.get('impact_reward', 0.0) * ipain
      reward += r_tilt + r_impact
      self.prev_rate[k] = w
      dead = e <= 0.0
      if dead:
        reward += cfg['death']
      else:
        # Per-step alive bonus (Alex 12-10): with k = 0, survival is the only
        # reward and dying (terminal) is what costs.
        reward += cfg.get('alive', 0.0)
        self.deaths[k] += 1
      results.append(dict(reward=reward, dead=dead, pain=pain, impact=impact,
                          upright=upright, charging=rate[k],
                          r_energy=r_energy, r_tilt=r_tilt, r_impact=r_impact))
    if move:
      self._place_pads()
    if self.t % cfg['cam_every'] == 0 or self.t == 1:
      for k in range(self.n):
        self._render(k)
    self.out = results

  def sensors(self, k):
    rng = self.rng
    speed = self.speed(k)
    noisy = speed * (1 + 0.02 * rng.randn(2)) + 30 * rng.randn(2)
    th = self.theta(k) + 0.003 * rng.randn()
    w = self.omega(k) + 0.05 * rng.randn()
    return noisy, th, w


class Arena(embodied.Env):
  """One robot of a shared arena (an env slot)."""

  def __init__(self, task='fight', index=0, robots=2, hz=65.0, life_s=300.0,
               half=1.0, charger='exclusive', display=False, energy0=1.0,
               drain_s=120.0, charge_s=10.0, charge_max_s=20.0, charger_r=0.08,
               still=0.10, place_min=0.5, pad_gap=0.35, solo=0.0, k=10.0,
               death=0.0, balance=0.0, balance_gate=2.0, render=96, fovea=32,
               alive=0.0, periph=32, cam_every=2, pain=True, vision='split', eye=48,
               eye_fovea=8, eye_reach=48, eye_mode='linear', meshes='', posture=0.0,
               posture_ok_deg=3.0, faces=False, face_grid='', gaze_scale=1.0,
               gaze_tau_s=0.0, gaze_mode='smooth', eyes_follow_gaze=True, cam_fov=70.0, voice='',
               ears='mono', voice_cost=0.5, posture_reward=0.0,
               impact_reward=0.0, posture_ok_frac=0.7, body='v2', charge_upright_frac=0.0,
               spawn='bumper', seed=0, logdir=None):
    del task, logdir
    self.robots = int(robots)
    self.slot = int(index) % self.robots
    self.wid = (int(seed), int(index) // self.robots)
    self.cfg = dict(hz=hz, half=half, charger=charger, display=display,
                    energy0=energy0, drain_s=drain_s, charge_s=charge_s,
                    charge_max_s=charge_max_s, charger_r=charger_r,
                    still=still, place_min=place_min, pad_gap=pad_gap,
                    solo=solo, k=k, death=death, alive=float(alive), balance=balance,
                    balance_gate=balance_gate, render=render, cam_every=cam_every,
                    meshes=meshes, posture=posture,
                    posture_ok=math.radians(posture_ok_deg), faces=faces,
                    face_grid=os.path.expanduser(face_grid) if face_grid else '',
                    eyes_follow_gaze=bool(eyes_follow_gaze),
                    cam_fov=float(cam_fov), voice=str(voice or ''), ears=str(ears or 'mono'),
                    voice_cost=float(voice_cost),
                    posture_reward=float(posture_reward),
                    impact_reward=float(impact_reward),
                    posture_ok_frac=float(posture_ok_frac), body=str(body),
                    charge_upright_frac=float(charge_upright_frac),
                    spawn=str(spawn))
    self.life_steps = int(round(life_s * hz))
    self.fovea_px, self.periph_px = int(fovea), int(periph)
    self.pain = bool(pain)
    # gaze_scale < 1 keeps the gaze point in the middle of the frame, so the
    # retina never looks mostly outside the camera (e45085/86 pushed the
    # gaze to the edge and saw ~50% black).
    self.gaze_scale = float(gaze_scale)
    # gaze_tau_s > 0: the action sets a gaze target and the eye follows it
    # with this time constant, so the view stays stable unless the robot
    # really looks elsewhere (a learned gaze is otherwise near-random jitter,
    # e45085/86: ~0.2-0.55 change per step).
    self.gaze_follow = (1.0 - math.exp(-1.0 / (float(gaze_tau_s) * hz))
                        if gaze_tau_s else 1.0)
    # gaze_mode 'saccade': fixations and saccades instead of the low-pass
    # follow (Oculomotor); gaze_tau_s is then unused.
    assert gaze_mode in ('smooth', 'saccade', 'natural', 'agent'), gaze_mode
    # 'agent' (Alex 12-02): the policy alone decides where and when to look.
    # No size threshold (small jumps = the agent's microsaccades; one
    # continuum with saccades, Zuber, Stark & Cook 1965), no added randomness
    # (landing error comes only from the policy's own mis-aiming); physical
    # limits only: >= 0.1 s between jumps, >= 0.2 s between jumps larger than
    # 1 deg (option 2, Alex 12-02), main-sequence duration, eye still between
    # jumps.
    if gaze_mode == 'agent':
      self.oculo = Oculomotor(1.0 / float(hz), thresh=1e-3, refractory_s=0.1,
                              deg_per_unit=float(cam_fov) / 2, big_deg=1.0,
                              big_refractory_s=0.2)
    else:
      self.oculo = (Oculomotor(1.0 / float(hz), deg_per_unit=float(cam_fov) / 2,
                               natural=(gaze_mode == 'natural'), seed=int(seed) + 7919 * self.slot)
                    if gaze_mode in ('saccade', 'natural') else None)
    assert vision in ('split', 'retina'), vision
    self.vision = vision
    if vision == 'retina':
      from embodied.envs.retina import Retina
      self.retina = Retina(int(render), int(eye), int(eye_fovea), int(eye_reach),
                           mode=eye_mode)
    world = _WORLDS.get(self.wid)
    if world is None:
      world = World(self.robots, self.cfg, seed=hash(self.wid) % (2 ** 31))
      _WORLDS[self.wid] = world
    self.world = world
    world.slots[self.slot] = self
    self.gaze = np.zeros(2)
    self.done = True

  @property
  def obs_space(self):
    spaces = {
        'wheels': elements.Space(np.float32, (2,)),
        'orientation': elements.Space(np.float32, (2,)),
        'life': elements.Space(np.float32, (3,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
    }
    if self.vision == 'retina':
      spaces['eye'] = elements.Space(np.uint8, (self.retina.out,) * 2 + (3,))
    else:
      spaces['fovea'] = elements.Space(np.uint8, (self.fovea_px,) * 2 + (3,))
      spaces['periphery'] = elements.Space(
          np.uint8, (self.periph_px,) * 2 + (3,))
    if self.pain:
      spaces['cost'] = elements.Space(np.float32)
    if self.world.voice_mode:
      spaces['hear'] = elements.Space(np.float32, (HEAR_DIM,))
    for k in ('energy', 'charging', 'charges', 'age_s', 'theta_deg', 'upright',
              'impact', 'dist_charger', 'dist_other', 'speed', 'display_r',
              'display_g', 'display_b', 'r_energy', 'r_tilt', 'r_impact'):
      spaces[f'log/{k}'] = elements.Space(np.float32)
    return spaces

  @property
  def act_space(self):
    spaces = {
        'reset': elements.Space(bool),
        'drive': elements.Space(np.float32, (2,), -1.0, 1.0),
        'gaze': elements.Space(np.float32, (2,), -1.0, 1.0),
    }
    if self.cfg['display']:
      spaces['display'] = elements.Space(np.float32, (3,), -1.0, 1.0)
    if self.world.voice_mode == 'action':
      spaces['voice'] = elements.Space(np.float32, (VOICE_DIM,), -1.0, 1.0)
    return spaces

  def step(self, action):
    w, k = self.world, self.slot
    if action['reset'] or self.done:
      if not self.done or w.age[k] > 0 or w.t > 0:
        w._spawn(k)
      self.done = False
      self.gaze = np.zeros(2)
      if self.oculo is not None:
        self.oculo.reset()
      if self.slot == 0 and w.out[0] is None:
        w.advance()
      return self._obs(dict(reward=0.0, dead=False, pain=0.0, impact=0.0,
                            upright=0.0, charging=0.0), first=True)
    w.pending[k] = np.asarray(action['drive'], np.float64)
    target = self.gaze_scale * np.clip(
        np.asarray(action['gaze'], np.float64), -1.0, 1.0)
    if self.oculo is not None:
      self.gaze = self.oculo.step(target)
    else:
      self.gaze = self.gaze + self.gaze_follow * (target - self.gaze)
    w.face_gaze[k] = self.gaze
    if w.voice_mode == 'action' and 'voice' in action:
      v = np.clip(np.asarray(action['voice'], np.float64), -1, 1)
      w.voice[k] = np.array([(v[0] + 1) / 2, *v[1:]])
    if self.cfg['display'] and 'display' in action:
      w.display[k] = (np.clip(np.asarray(action['display'], np.float64),
                              -1, 1) + 1) / 2
    if self.slot == 0:
      w.advance()
    res = w.out[k] or dict(reward=0.0, dead=False, pain=0.0, impact=0.0,
                           upright=0.0, charging=0.0)
    last = res['dead'] or w.age[k] >= self.life_steps
    self.done = last
    return self._obs(res, last=last, terminal=res['dead'])

  def _obs(self, res, first=False, last=False, terminal=False):
    w, k = self.world, self.slot
    speed, th, rate = w.sensors(k)
    n, f = w.render_px, self.fovea_px
    span = (n - f) / 2
    cx = int(round(span + self.gaze[0] * span))
    cy = int(round(span - self.gaze[1] * span))
    frame = w.frames[k]
    fovea = frame[cy:cy + f, cx:cx + f].copy()
    kk = n // self.periph_px
    periph = frame.reshape(self.periph_px, kk, self.periph_px, kk, 3).mean(
        (1, 3)).astype(np.uint8)
    others = [w.xy(j) for j in range(w.n) if j != k]
    dist_other = min((np.linalg.norm(w.xy(k) - o) for o in others),
                     default=0.0)
    f32 = np.float32
    obs = dict(
        wheels=np.clip(speed * 3.3e-4, -3, 3).astype(f32),
        orientation=np.clip([th / 0.18, rate / 3.0], -3, 3).astype(f32),
        life=np.array([*self.gaze, w.energy[k]], f32),
        reward=f32(res['reward']), is_first=first, is_last=last,
        is_terminal=terminal)
    if self.vision == 'retina':
      obs['eye'] = self.retina(frame, self.gaze)
    else:
      obs['fovea'], obs['periphery'] = fovea, periph
    if self.pain:
      obs['cost'] = f32(res['pain'])
    if w.voice_mode:
      obs['hear'] = hear(w.xy(k), w.yaw(k), [
          (w.xy(j), w.voice[j]) for j in range(w.n) if j != k],
          ears=w.ears).astype(f32)
    obs.update({
        'log/energy': f32(w.energy[k]), 'log/charging': f32(res['charging']),
        'log/charges': f32(w.charges[k]),
        'log/age_s': f32(w.age[k] / w.hz),
        'log/theta_deg': f32(math.degrees(th)),
        'log/upright': f32(res['upright']), 'log/impact': f32(res['impact']),
        'log/dist_charger': f32(min(np.linalg.norm(w.xy(k) - p)
                                    for p in w.pads_xy)),
        'log/dist_other': f32(dist_other),
        'log/speed': f32(np.abs(speed).mean() / WHEEL_TOP),
        'log/display_r': f32(w.display[k][0]),
        'log/display_g': f32(w.display[k][1]),
        'log/display_b': f32(w.display[k][2]),
        'log/r_energy': f32(res.get('r_energy', 0.0)),
        'log/r_tilt': f32(res.get('r_tilt', 0.0)),
        'log/r_impact': f32(res.get('r_impact', 0.0))})
    return obs

  def close(self):
    w = self.world
    w.slots.pop(self.slot, None)
    if not len(w.slots) and _WORLDS.get(self.wid) is w:
      if w._renderer is not None:
        w._renderer.close()
      del _WORLDS[self.wid]
