"""Stand-in for the phone in onboard mode: the real PolicyRunner and receiver, no robot.

Runs the same two modules the dreamerBridge app runs
(`dreamerv3/deploy/policy_runner.py`, `dreamerv3/deploy/bridge_link.py`, both
verbatim copies) on a fixed clock, so the trainer's link -- every observation
recorded, weights pushed in the background -- can be measured at a given rate
without a phone. Starts without weights, lets the trainer drive until its first
push lands (the same bootstrap the app does), then reconnects onboard.

Prints, and writes as JSON with --out, what matters for the link: the rate it
held, how late ticks were and what the policy step cost, split by whether a
weight push was arriving at the time, plus how many pushes were installed and
how old the weights were.

With --restart_every it also plays the dashboard's RESTART button against a
tools/robot/demo.sh job: asks for a fresh run every so many seconds, follows
the trainer to the next session and times each restart (to the new session's
hello, and to its first weights), holding the wheels in between as the app
does.

  .venv/bin/python tools/robot/dev/fake_onboard_phone.py --port 3000 --hz 50 --seconds 300

Camera (docs/robot/CAMERA.md): when the trainer's hello carries `camera`
(env.robot.camera), the fake phone renders a synthetic front-camera frame
(a horizon that moves with the tilt, a drifting landmark, noise) at
--cam_fps, forms the retina with deploy/numpy_vision.Eye exactly as the app
does, and ships it as each obs frame's blob.
"""

import argparse
import json
import pathlib
import socket
import struct
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# policy_runner imports numpy_policy flat, as it does in the app.
sys.path.insert(0, str(ROOT / 'dreamerv3' / 'deploy'))

from dreamerv3.deploy import bridge_link  # noqa: E402
from dreamerv3.deploy.policy_runner import PolicyRunner  # noqa: E402
from dreamerv3.deploy.numpy_vision import Eye  # noqa: E402

PROTOCOL = 3


def write(sock, header, blob=b''):
  payload = json.dumps(dict(header, blob_len=len(blob))).encode('utf-8')
  sock.sendall(struct.pack('>I', len(payload)) + payload + blob)


def connect(args, runner, directory):
  # Through a relay (an ssh -L port) the connection itself always succeeds
  # and a trainer that is not listening yet shows as a reset before the
  # hello, so that is retried too, as the app does.
  deadline = time.time() + args.connect_timeout
  while True:
    try:
      return _connect_once(args, runner, directory)
    except OSError as e:
      if time.time() > deadline:
        raise
      print(f'waiting for the trainer at {args.host}:{args.port} ({e})')
      time.sleep(1.0)


def _connect_once(args, runner, directory):
  sock = socket.create_connection((args.host, args.port), timeout=30.0)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  write(sock, dict(type='hello', protocol=PROTOCOL, control_hz=args.hz,
                   robot_id=1, onboard=runner.ready, policy_stamp=runner.stamp,
                   pace='clock', max_hz=args.hz, wchunk=True,
                   wstreams=not args.no_streams, wdelta=not args.no_streams))
  receiver = bridge_link.Receiver(
      sock, build=lambda blob, header: PolicyRunner.build_blob(
          blob, directory + '/policy.npz'))
  try:
    hello, _ = receiver.get(timeout=60.0)
  except OSError:
    receiver.close()
    sock.close()
    raise
  assert hello['type'] == 'hello', hello
  # Weight pushes over connections of their own, as the app opens them:
  # to --wports when given (a relay's local ports), else n times to the
  # trainer's own stream port.
  receiver.streams = None
  ws = hello.get('wstreams')
  if ws:
    ports = [int(p) for p in args.wports.split(',')] if args.wports \
        else [int(ws['port'])] * int(ws['n'])
    receiver.streams = bridge_link.WeightStreams(
        [(args.host, p) for p in ports], ws['session'],
        receiver.deliver_weights)
  onboard = bool(hello.get('onboard')) and runner.ready
  print(f'connected ({"onboard" if onboard else "trainer drives"}): '
        f'run={hello.get("run")} restart={hello.get("restart")} '
        f'hold={hello.get("hold")}', flush=True)
  return sock, receiver, onboard, hello


class Body:
  """A cartpole-ish tilt so the sensors are not constant."""

  def __init__(self, dt):
    self.dt = dt
    self.theta = 0.0
    self.omega = 0.0
    self.left = 0.0
    self.right = 0.0

  def step(self, left, right):
    push = 0.5 * (left + right)
    self.omega += self.dt * (8.0 * self.theta - 6.0 * push)
    self.theta = float(np.clip(self.theta + self.dt * self.omega, -0.12, 0.18))
    self.left, self.right = 3000.0 * left, 3000.0 * right

  def sensors(self):
    return dict(theta=self.theta, angular_velocity=self.omega,
                wheel_speed_l=self.left, wheel_speed_r=self.right,
                wheel_distance_l=0.0, wheel_distance_r=0.0,
                wheel_count_l=0.0, wheel_count_r=0.0, battery_voltage=4.0,
                charger_voltage=0.0, coil_voltage=0.0)


class Commands:
  """The app's 'auto' command sampler, roughly: a random (forward, turn)
  held for 2-5 s, zero 30% of the time. Only a command-task trainer reads it."""

  def __init__(self, seed=0):
    self.rng = np.random.RandomState(seed)
    self.cmd = [0.0, 0.0]
    self.until = 0.0

  def tick(self):
    now = time.monotonic()
    if now >= self.until:
      zero = self.rng.rand() < 0.3
      self.cmd = [0.0, 0.0] if zero else [
          float(x) for x in self.rng.uniform(-1, 1, 2)]
      self.until = now + self.rng.uniform(2.0, 5.0)
    return list(self.cmd)


class Camera:
  """A synthetic front camera running on its own clock: the newest frame
  as (frame_id, frame, taken), as the app's EyeCamera.latest() gives it."""

  def __init__(self, body, size, fps):
    self.body, self.size, self.period = body, int(size), 1.0 / float(fps)
    self.t0 = time.monotonic()
    self.cache = (None, None, None)
    y, x = np.mgrid[0:self.size, 0:self.size].astype(np.float32)
    self.x, self.y = x / self.size, y / self.size
    self.rng = np.random.default_rng(0)

  def __call__(self):
    now = time.monotonic()
    fid = int((now - self.t0) / self.period)
    if fid != self.cache[0]:
      self.cache = (fid, self.render(fid), now)
    return self.cache

  def render(self, fid):
    # Leaning forward (theta > 0) tips the camera down: the horizon rises.
    horizon = 0.45 - 2.0 * self.body.theta
    floor = (self.y > horizon).astype(np.float32)
    cx = 0.5 + 0.35 * np.sin(0.05 * fid)
    mark = (((self.x - cx) ** 2 + (self.y - horizon - 0.15) ** 2)
            < 0.004).astype(np.float32)
    img = np.stack([150 - 60 * floor + 100 * mark, 170 - 40 * floor,
                    210 - 120 * floor - 100 * mark], -1)
    img += self.rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def pct(values, q):
  return float(np.percentile(values, q)) if len(values) else float('nan')


def main(argv=None):
  parser = argparse.ArgumentParser()
  parser.add_argument('--host', default='127.0.0.1')
  parser.add_argument('--port', type=int, default=3000)
  parser.add_argument('--hz', type=float, default=50.0)
  parser.add_argument('--seconds', type=float, default=120.0)
  parser.add_argument('--connect_timeout', type=float, default=600.0)
  parser.add_argument('--out', default='')
  parser.add_argument('--restart_every', type=float, default=0.0)
  parser.add_argument('--no_streams', action='store_true',
                      help='do not offer weight streams (an older app)')
  parser.add_argument('--wports', default='',
                      help='comma-separated stream ports, as trainer.json wports')
  parser.add_argument('--cam_fps', type=float, default=30.0,
                      help='synthetic camera rate, when the trainer asks for it')
  args = parser.parse_args(argv)

  directory = tempfile.mkdtemp(prefix='fake_phone_weights_')
  runner = PolicyRunner()
  body = Body(1.0 / args.hz)
  commands = Commands()
  period = 1.0 / args.hz
  sock, receiver, onboard, hello = connect(args, runner, directory)
  hold = bool(hello.get('hold'))
  # The camera, if the trainer asks for it: our own Eye while the trainer
  # drives; the runner's (from its manifest) once it holds a camera policy.
  cam = hello.get('camera')
  camera = Camera(body, cam['render'], args.cam_fps) if cam else None
  if cam:
    runner.eye = Eye(source=camera, **cam)
  eye_ms = []
  restarts = []        # [asked, new hello, first weights], monotonic s
  last_restart = time.monotonic()

  late_ms, policy_ms, during = [], [], []
  wtiming = []         # the last push's report, sent with the next obs
  installs, ages = [], []
  sent = 0
  seq = 0
  start = None
  next_tick = time.monotonic()
  last_frames = 0
  while True:
    now = time.monotonic()
    if onboard and start is None:
      start = now
    if start is not None and now - start >= args.seconds:
      break
    # Pace on a fixed grid, like the app's max_hz slots.
    next_tick += period
    if next_tick < now - period:
      next_tick = now + period
    remaining = next_tick - time.monotonic()
    if remaining > 0:
      time.sleep(remaining)
    tick = time.monotonic()
    # Whether a weight push was arriving: bytes for one landed this tick.
    pushing = receiver._partial is not None or bool(
        receiver.streams and receiver.streams.receiving)
    if (args.restart_every and onboard and hello.get('restart')
        and tick - last_restart >= args.restart_every):
      last_restart = tick
      print('asking for a fresh run', flush=True)
      restarts.append([tick, None, None])
      try:
        write(sock, dict(type='restart'))
        while True:   # until the trainer goes away
          receiver.get(timeout=30.0)
      except (OSError, ConnectionError):
        pass
      receiver.close()
      receiver.streams and receiver.streams.close()
      sock.close()
      sock, receiver, onboard, hello = connect(args, runner, directory)
      restarts[-1][1] = time.monotonic()
      hold = bool(hello.get('hold'))
      next_tick = time.monotonic()
      continue
    if onboard:
      snap = body.sensors()
      cmd = commands.tick()
      obs, act = runner.act(snap, cmd)
      if hold:
        act = [0.0, 0.0]
      body.step(act[0], act[1])
      applied = time.monotonic()
      seq += 1
      eye, blob = (bridge_link.eye_frame(
          obs, runner.gaze_act, runner.eye.frame_t, tick)
          if runner.eye is not None else ({}, b''))
      conv = getattr(runner.policy, '_conv', None)
      if conv is not None and conv.fresh:
        eye_ms.append(conv.last_ms)
      write(sock, dict(type='obs', step=seq, seq=seq, t=time.time(), fresh=True,
                       pace='clock', act=act, is_first=runner.was_first,
                       cmd=cmd, cmd_src='auto',
                       wait_ms=0.0, work_ms=(applied - tick) * 1e3,
                       policy_ms=runner.last_ms, policy_stamp=runner.stamp,
                       **({'wtiming': wtiming.pop()} if wtiming else {}),
                       **eye, sensors=snap), blob)
      sent += 1
      if start is not None:
        late_ms.append((tick - next_tick) * 1e3)
        policy_ms.append(runner.last_ms)
        during.append(pushing)
    else:
      seq += 1
      eye, blob = ({}, b'')
      if runner.eye is not None:
        o = runner.eye.observe()
        eye, blob = bridge_link.eye_frame(o, None, runner.eye.frame_t, tick)
      write(sock, dict(type='obs', step=seq, seq=seq, t=time.time(),
                       fresh=True, sensors=body.sensors(),
                       cmd=commands.tick(), cmd_src='auto', **eye), blob)
    # Drain what the receiver finished, as the app's drain_control does.
    while True:
      frame = receiver.get_nowait()
      if frame is None:
        break
      header, payload = frame
      kind = header.get('type')
      if kind == 'weights_failed':
        wtiming[:] = [dict(stamp=header.get('stamp'), failed=True,
                           error=header.get('error'))]
      if kind == 'weights_ready':
        stamp = header.get('stamp')
        runner.install(payload, stamp)
        wtiming[:] = [dict(stamp=stamp, recv_s=header.get('recv_s'),
                           build_ms=round(header.get('build_ms', 0.0), 1))]
        if hold:
          hold = False
          if restarts and restarts[-1][2] is None:
            restarts[-1][2] = time.monotonic()
            r = restarts[-1]
            print(f'restart: new session after {r[1] - r[0]:.1f}s, its '
                  f'weights after {r[2] - r[0]:.1f}s', flush=True)
        try:
          ages.append(time.time() - int(stamp) / 1e9)
        except (TypeError, ValueError):
          pass
        installs.append(header.get('build_ms', 0.0))
        if not onboard:
          print('got a policy; reconnecting onboard')
          receiver.close()
          receiver.streams and receiver.streams.close()
          sock.close()
          sock, receiver, onboard, hello = connect(args, runner, directory)
          next_tick = time.monotonic()
          break
      elif kind == 'act':
        body.step(header['left'], header['right'])
        if runner.eye is not None:
          if header.get('reset'):
            runner.eye.reset()
          else:
            runner.eye.move(header.get('gaze'))
      elif kind == 'ctrl' and header.get('reset'):
        runner.reset()
  receiver.close()
  receiver.streams and receiver.streams.close()
  sock.close()

  late = np.array(late_ms)
  pol = np.array(policy_ms)
  dur = np.array(during, bool)
  stats = dict(
      hz=args.hz, seconds=args.seconds, sent=sent,
      achieved_hz=sent / args.seconds,
      late_p50_ms=pct(late, 50), late_p99_ms=pct(late, 99),
      late_max_ms=float(late.max()) if len(late) else float('nan'),
      late_p99_push_ms=pct(late[dur], 99), late_p99_idle_ms=pct(late[~dur], 99),
      policy_p50_ms=pct(pol, 50), policy_p99_ms=pct(pol, 99),
      policy_p99_push_ms=pct(pol[dur], 99), policy_p99_idle_ms=pct(pol[~dur], 99),
      ticks_during_push=int(dur.sum()),
      weights_installed=len(installs),
      build_ms_p50=pct(installs, 50),
      push_interval_s=(args.seconds / len(installs)) if installs else None,
      streams=len(receiver.streams.addresses) if receiver.streams else 0,
      weight_age_p50_s=pct(ages, 50), weight_age_max_s=max(ages) if ages else None,
      restarts=[[round(b - a, 2) if b else None, round(c - a, 2) if c else None]
                for a, b, c in restarts],
      camera=bool(cam), camera_frames=runner.eye.frames if runner.eye else 0,
      conv_ms_p50=pct(eye_ms, 50), conv_ms_p99=pct(eye_ms, 99),
  )
  print(json.dumps(stats, indent=1))
  if args.out:
    pathlib.Path(args.out).write_text(json.dumps(stats, indent=1))


if __name__ == '__main__':
  main()
