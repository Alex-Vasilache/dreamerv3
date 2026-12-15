"""The robot's eye on the phone: retina, gaze and conv encoder in pure numpy.

The real-robot twin of the arena's vision (embodied/envs/arena.py with
`vision: retina`): one gaze-centred image, sharp in the middle and coarser
toward the edges, taken from the phone's front camera and moved by the
agent's `gaze` action. See docs/robot/CAMERA.md for the design.

Three pieces, all numpy only and no repo imports, because this file is
copied verbatim into the dreamerBridge app beside numpy_policy.py and
policy_runner.py (Chaquopy flat layout):

* `Retina`: embodied/envs/retina.Retina, output bit for bit (checked by
  tools/robot/dev/test_numpy_vision.py), but split so the integral image is
  built once per camera frame (`set_frame`) and each control step only
  gathers 4 x 48 x 48 corners at the current gaze.
* `Eye`: the gaze state and the frame cadence. The gaze follows the action
  as the arena's `gaze_mode smooth` does (a first-order low pass with time
  constant `gaze_tau_s`, target = gaze_scale * clip(action)); a new camera
  frame is taken every `cam_every` control steps, like the arena's render.
* `ConvEncoder`: the image half of dreamerv3/rssm.Encoder (strided or
  max-pooled 'same' convolutions, rms norm over channels, silu), run on the
  exported `enc/cnn{i}` weights. NumpyPolicy._encode appends its tokens to
  the MLP tokens, as the JAX encoder concatenates them.
"""

import time

import numpy as np

__all__ = ['Retina', 'Eye', 'ConvEncoder', 'camera_settings']

F32 = np.float32


def camera_settings(eye=48, fovea=4, reach=96, mode='ecc', render=192,
                    cam_every=2, gaze=True, gaze_scale=0.5, gaze_tau_s=0.08,
                    hz=65.0):
  """The camera block the trainer's hello and the policy manifest carry
  (env.robot cam_* keys); Eye(**camera_settings(...)) builds the eye."""
  return dict(eye=int(eye), fovea=int(fovea), reach=int(reach), mode=str(mode),
              render=int(render), cam_every=int(cam_every), gaze=bool(gaze),
              gaze_scale=float(gaze_scale), gaze_tau_s=float(gaze_tau_s),
              hz=float(hz))


class Retina:
  """embodied/envs/retina.Retina, split into a per-frame and a per-step half.

  The original pads the frame with `reach + 2` black pixels and takes the
  integral image of the padded float64 frame every call. Black padding adds
  nothing to a box sum, so here the integral image is of the frame alone
  (int32: 192 x 192 x 255 < 2^31, so the sums are exact), indices are clipped
  into it, and the box area still counts the black pixels outside the frame.
  The box edges are rounded on the padded grid exactly as the original does,
  so the output is identical, not merely close.
  """

  def __init__(self, frame=96, out=48, fovea=8, reach=48, mode='linear'):
    assert out % 2 == 0
    self.frame, self.out = int(frame), int(out)
    half = out // 2
    self.fovea, self.reach = int(fovea), int(reach)
    assert self.fovea < half and self.reach > self.fovea
    m = half - self.fovea
    slope = (self.reach - self.fovea) / m
    u = np.arange(-half, half + 1, dtype=np.float64)
    a = np.abs(u)
    if mode == 'ecc':
      c = (self.reach - self.fovea - m) / (m * (m - 1) / 2)
      sizes = 1.0 + c * np.arange(m)
      outer = self.fovea + np.concatenate([[0.0], np.cumsum(sizes)])
      edge = np.where(a <= self.fovea, a, outer[np.clip(
          (a - self.fovea).astype(int), 0, m)])
    else:
      assert mode == 'linear', mode
      edge = np.where(a <= self.fovea, a, self.fovea + (a - self.fovea) * slope)
    self.edges = np.sign(u) * edge
    self.pad = self.reach + 2
    self._integ = None

  def set_frame(self, frame):
    """frame (frame, frame, 3) uint8: build its integral image."""
    frame = np.asarray(frame)
    n = self.frame
    assert frame.shape == (n, n, 3), (frame.shape, n)
    integ = np.zeros((n + 1, n + 1, 3), np.int32)
    np.cumsum(frame, 0, dtype=np.int32, out=integ[1:, 1:])
    np.cumsum(integ[1:, 1:], 1, out=integ[1:, 1:])
    self._integ = integ

  def sample(self, gaze):
    """The retina image (out, out, 3) uint8 at gaze (x right, y up, [-1, 1])
    on the frame of the last set_frame; black before the first."""
    if self._integ is None:
      return np.zeros((self.out, self.out, 3), np.uint8)
    n, p = self.frame, self.pad
    big = n + 2 * p
    cx = p + (n / 2) + float(gaze[0]) * (n / 2)
    cy = p + (n / 2) - float(gaze[1]) * (n / 2)
    xs = np.clip(np.round(cx + self.edges).astype(int), 0, big)
    ys = np.clip(np.round(cy + self.edges).astype(int), 0, big)
    x0, x1 = xs[:-1], np.maximum(xs[1:], xs[:-1] + 1)
    y0, y1 = ys[:-1], np.maximum(ys[1:], ys[:-1] + 1)
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :])[..., None]
    # Padded grid -> frame integral: everything left of / above the frame is
    # 0, everything right of / below it the full row / column sum.
    x0, x1 = np.clip(x0 - p, 0, n), np.clip(x1 - p, 0, n)
    y0, y1 = np.clip(y0 - p, 0, n), np.clip(y1 - p, 0, n)
    I = self._integ
    s = (I[y1][:, x1] - I[y0][:, x1] - I[y1][:, x0] + I[y0][:, x0])
    return np.clip(s / area, 0, 255).astype(np.uint8)

  def __call__(self, frame, gaze):
    """Same call as embodied/envs/retina.Retina."""
    self.set_frame(frame)
    return self.sample(gaze)


class Eye:
  """Gaze, camera cadence and retina for one robot.

  `observe()` once per control step returns {'eye': (out, out, 3) uint8,
  'gaze_pos': (2,) float32} -- the image at the current gaze and the gaze itself
  (the arena's agent sees its gaze too, in `life`). `move(action)` after the
  policy decided applies the gaze action for the next step, which is the
  arena's order: step(action) moves the gaze, then the observation is taken.

  Frames come from `set_frame` (pushed) or from `source()` (pulled every
  `cam_every` steps): a callable returning (frame_id, frame) for the newest
  frame, or None when there is none yet. A frame whose id has not changed is
  not rebuilt.
  """

  def __init__(self, eye=48, fovea=4, reach=96, mode='ecc', render=192,
               cam_every=2, gaze=True, gaze_scale=0.5, gaze_tau_s=0.08,
               hz=65.0, source=None):
    self.retina = Retina(render, eye, fovea, reach, mode)
    self.render = int(render)
    self.cam_every = max(1, int(cam_every))
    self.gaze_on = bool(gaze)
    self.gaze_scale = float(gaze_scale)
    self.follow = (1.0 - np.exp(-1.0 / (float(gaze_tau_s) * float(hz)))
                   if gaze_tau_s else 1.0)
    self.source = source
    self.gaze = np.zeros(2, np.float64)
    self.t = 0
    self.frame_id = None
    self.frames = 0          # frames taken into the retina
    self.frame_t = None      # monotonic time the current frame was taken
    self._img = None         # cached image for (frame, gaze)
    self._prepared = None    # the next step's observation, taken early

  def reset(self):
    """A new episode: the gaze back to the centre, as the arena does."""
    self.gaze = np.zeros(2, np.float64)
    self.t = 0
    self._img = None
    self._prepared = None

  def set_frame(self, frame, frame_id=None, taken=None):
    """frame: (render, render, 3) uint8, or its raw bytes (row-major RGB)."""
    if isinstance(frame, (bytes, bytearray, memoryview)):
      frame = np.frombuffer(frame, np.uint8)
    frame = np.asarray(frame, np.uint8).reshape(self.render, self.render, 3)
    self.retina.set_frame(frame)
    self.frame_id = frame_id
    self.frames += 1
    self.frame_t = taken
    self._img = None

  def _pull(self):
    if self.source is None:
      return
    got = self.source()
    if got is None:
      return
    frame_id, frame = got[0], got[1]
    if frame_id is not None and frame_id == self.frame_id:
      return
    self.set_frame(frame, frame_id, got[2] if len(got) > 2 else None)

  def observe(self, advance=True):
    """This step's {'eye', 'gaze_pos'}. advance=False (warm-ups, benchmarks)
    neither takes a frame nor counts a step. After prepare(), the next
    advancing call returns what prepare() took."""
    if advance and self._prepared is not None:
      obs, self._prepared = self._prepared, None
      return obs
    if advance:
      if self.t % self.cam_every == 0:
        self._pull()
      self.t += 1
    if self._img is None:
      self._img = self.retina.sample(self.gaze)
    return {'eye': self._img, 'gaze_pos': self.gaze.astype(F32)}

  def prepare(self):
    """Take the next step's observation now (PolicyRunner.prepare, in the
    slack after the wheels were driven), so its conv tokens can be computed
    before the sensors are read. The frame is then up to a control period
    older than at observe() time; the camera's own latency is larger."""
    self._prepared = None
    self._prepared = self.observe()
    return self._prepared

  def move(self, action):
    """Apply a gaze action in [-1, 1]^2 (ignored with gaze off)."""
    if not self.gaze_on or action is None or len(action) < 2:
      return
    target = self.gaze_scale * np.clip(
        np.asarray(action[:2], np.float64), -1.0, 1.0)
    new = self.gaze + self.follow * (target - self.gaze)
    if not np.array_equal(new, self.gaze):
      self._img = None
      self._prepared = None
    self.gaze = new


# --- the conv half of rssm.Encoder -----------------------------------------


def _silu(x):
  return x / (1.0 + np.exp(-x, dtype=F32))


def _rms_norm(x, scale, eps=1e-4):
  mean2 = np.mean(np.square(x), axis=-1, keepdims=True)
  return x * (scale / np.sqrt(mean2 + eps))


def _same_pad(size, k, stride):
  out = (size + stride - 1) // stride
  total = max((out - 1) * stride + k - size, 0)
  return out, total // 2, total - total // 2


def conv2d_same(x, kernel, bias, stride=1):
  """nets.Conv2D with pad 'same': x (H, W, Cin), kernel (K, K, Cin, Cout).

  As one matmul over gathered patches (im2col): K*K strided slices of the
  padded input side by side, times the kernel flattened to (K*K*Cin, Cout).
  Same padding split as XLA's ('same': the extra pixel goes after)."""
  H, W, C = x.shape
  ky, kx, cin, cout = kernel.shape
  assert cin == C, (x.shape, kernel.shape)
  oh, py0, py1 = _same_pad(H, ky, stride)
  ow, px0, px1 = _same_pad(W, kx, stride)
  xp = np.pad(x, ((py0, py1), (px0, px1), (0, 0)))
  cols = np.empty((oh, ow, ky, kx, C), x.dtype)
  for dy in range(ky):
    for dx in range(kx):
      cols[:, :, dy, dx] = xp[dy:dy + (oh - 1) * stride + 1:stride,
                              dx:dx + (ow - 1) * stride + 1:stride]
  y = cols.reshape(oh * ow, ky * kx * C) @ kernel.reshape(ky * kx * cin, cout)
  return (y + bias).reshape(oh, ow, cout)


class ConvEncoder:
  """The image tokens of rssm.Encoder for one observation.

  `cnn` is the manifest's meta['cnn'] (export.py): the image keys (sorted,
  concatenated on channels as the JAX encoder does), the layer count,
  `strided`, `outer`, `act`. Weights are the policy's dict, keys
  enc/cnn{i}/kernel, enc/cnn{i}/bias, enc/cnn{i}norm/scale.
  The last image and its tokens are kept, so asking twice for the same
  array object (a step where neither the frame nor the gaze moved, or a
  prepare() that already encoded it) costs nothing.
  """

  def __init__(self, w, cnn):
    self.w, self.cnn = w, cnn
    self.layers = int(cnn['layers'])
    self.keys = list(cnn['keys'])
    self.strided = bool(cnn.get('strided', False))
    self.outer = bool(cnn.get('outer', False))
    assert cnn.get('act', 'silu') == 'silu', cnn.get('act')
    assert cnn.get('norm', 'rms') == 'rms', cnn.get('norm')
    self._last = (None, None)
    self.last_ms = 0.0     # the last real encode's time
    self.fresh = False     # whether the last call encoded (not cached)

  def __call__(self, obs):
    imgs = [obs[k] for k in self.keys]
    if len(imgs) == 1 and self._last[0] is imgs[0]:
      self.fresh = False
      return self._last[1]
    t0 = time.perf_counter()
    tokens = self.encode(np.concatenate(
        [np.asarray(i) for i in imgs], -1) if len(imgs) > 1 else imgs[0])
    self.last_ms = (time.perf_counter() - t0) * 1e3
    self.fresh = True
    if len(imgs) == 1:
      self._last = (imgs[0], tokens)
    return tokens

  def encode(self, img):
    w = self.w
    x = np.asarray(img, F32) * F32(1 / 255) - F32(0.5)
    for i in range(self.layers):
      k, b = w[f'enc/cnn{i}/kernel'], w[f'enc/cnn{i}/bias']
      if self.outer and i == 0:
        x = conv2d_same(x, k, b, 1)
      elif self.strided:
        x = conv2d_same(x, k, b, 2)
      else:
        x = conv2d_same(x, k, b, 1)
        H, W, C = x.shape
        x = x.reshape(H // 2, 2, W // 2, 2, C).max((1, 3))
      x = _silu(_rms_norm(x, w[f'enc/cnn{i}norm/scale']))
    return x.reshape(-1)
