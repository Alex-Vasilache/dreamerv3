"""A gaze-centred retina: one image, sharp in the middle, coarse at the edges.

Alex, 2026-11-25: instead of a separate fovea crop and periphery image, the
robot sees one image centred on its gaze point, like an eye: full camera
resolution at the centre and coarser towards the edges, so moving the gaze
moves the whole view.

The warp is separable and piecewise linear per axis. Output pixel offsets
from the centre |u| <= `fovea` map 1:1 to camera pixels; beyond that each
output pixel covers `slope` camera pixels, out to `reach` camera pixels from
the gaze point. Every output pixel is the mean of the camera pixels in its
box (an exact box filter, from an integral image), so the surround is
blurred, not aliased. Camera pixels outside the frame are black.

Defaults: 48 px out, fovea +-8 px (16 px of the 96 px frame, ~12 deg of the
70 deg camera), reach 48 px: looking straight ahead the robot sees exactly
the whole frame; looking aside, the far side goes dark (outside the camera).
"""

import numpy as np


class Retina:

  def __init__(self, frame=96, out=48, fovea=8, reach=48, mode='linear'):
    """mode 'linear': constant pixel size outside the fovea (the original).
    mode 'ecc' (Alex 12-01, human-like): pixel size grows linearly with
    eccentricity outside the fovea, size = 1 + c*(u - fovea), as human
    acuity falls ~ 1 + E/E2 (Strasburger, Rentschler & Juttner 2011); c is
    solved so the edge still reaches `reach` camera pixels."""
    assert out % 2 == 0
    self.frame, self.out = int(frame), int(out)
    half = out // 2
    self.fovea = int(fovea)
    self.reach = int(reach)
    assert self.fovea < half and self.reach > self.fovea
    m = half - self.fovea
    slope = (self.reach - self.fovea) / m
    # Edges of the output pixels, as offsets from the gaze point.
    u = np.arange(-half, half + 1, dtype=np.float64)
    a = np.abs(u)
    if mode == 'ecc':
      c = (self.reach - self.fovea - m) / (m * (m - 1) / 2)
      sizes = 1.0 + c * np.arange(m)
      outer = self.fovea + np.concatenate([[0.0], np.cumsum(sizes)])
      edge = np.where(a <= self.fovea, a, outer[np.clip(
          (a - self.fovea).astype(int), 0, m)])
      self.edge_size = float(sizes[-1])
    else:
      assert mode == 'linear', mode
      edge = np.where(a <= self.fovea, a, self.fovea + (a - self.fovea) * slope)
      self.edge_size = float(slope)
    self.edges = np.sign(u) * edge           # (out + 1,)
    self.pad = self.reach + 2
    self.slope = slope

  def __call__(self, frame, gaze):
    """frame (H, W, 3) uint8, gaze (2,) in [-1, 1] (x right, y up)."""
    n = self.frame
    p = self.pad
    img = np.zeros((n + 2 * p, n + 2 * p, 3), np.float64)
    img[p:p + n, p:p + n] = frame
    integ = np.zeros((img.shape[0] + 1, img.shape[1] + 1, 3), np.float64)
    integ[1:, 1:] = img.cumsum(0).cumsum(1)
    cx = p + (n / 2) + float(gaze[0]) * (n / 2)
    cy = p + (n / 2) - float(gaze[1]) * (n / 2)
    xs = np.clip(np.round(cx + self.edges).astype(int), 0, img.shape[1])
    ys = np.clip(np.round(cy + self.edges).astype(int), 0, img.shape[0])
    x0, x1 = xs[:-1], np.maximum(xs[1:], xs[:-1] + 1)
    y0, y1 = ys[:-1], np.maximum(ys[1:], ys[:-1] + 1)
    s = (integ[y1][:, x1] - integ[y0][:, x1] - integ[y1][:, x0]
         + integ[y0][:, x0])
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :])[..., None]
    return np.clip(s / area, 0, 255).astype(np.uint8)
