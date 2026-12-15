"""Simplified top-down view of an arena rollout: movement and where each robot looks.

From a tools/arena_rollout.py .npz. Per robot: position with a fading trail
(last `--trail` s), heading arrow, the camera's field of view (70 deg wedge)
and the gaze ray: horizontal angle from the gaze x offset, length to where
the gaze line meets the floor (gaze y: up/down; camera 0.12 m high, 15 deg
down). Also the charger pad(s), hits (red ring) and an energy bar.

  python tools/arena_topdown.py ROLL.npz OUT.mp4 [--seconds 60] [--title ...]
Also writes OUT.png (a still) and, with --summary OUT2.png, one static
figure of the whole rollout: paths coloured by time and the gaze landing
points.
"""

import argparse
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'
COLS = [(20, 20, 20), (0, 114, 178)]
HALF_FOV = math.radians(35)
CAM_H, CAM_PITCH, FAR = 0.12, math.radians(15), 2.0


def gaze_ray(gx, gy):
  """Horizontal angle offset (left positive) and floor distance of the gaze."""
  ang = -math.atan(gx * math.tan(HALF_FOV))          # gaze x right -> turn right
  down = CAM_PITCH - math.atan(gy * math.tan(HALF_FOV))
  dist = FAR if down <= 0.02 else min(FAR, CAM_H / math.tan(down))
  return ang, dist


def gaze_at_view_t(d, t):
  vt = d['view_t']
  v = int(np.searchsorted(vt, t, side='right') - 1)
  return d['gaze'][max(v, 0)]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('roll')
  p.add_argument('out')
  p.add_argument('--seconds', type=float, default=60.0)
  p.add_argument('--trail', type=float, default=5.0)
  p.add_argument('--title', default='')
  p.add_argument('--summary', default='')
  p.add_argument('--no_video', action='store_true')
  a = p.parse_args()
  d = dict(np.load(a.roll, allow_pickle=True))
  global HALF_FOV
  HALF_FOV = math.radians(float(d.get('cam_fov', 70.0)) / 2)
  hz = float(d['hz'])
  half = float(d['half'])
  x, y, yaw = d['x'], d['y'], d['yaw']
  T, n = x.shape
  pads = d['pad'].reshape(T, -1, 2)
  W = H = 900
  S = (W - 120) / (2 * half)
  ox, oy = W / 2, H / 2 + 20
  px = lambda X, Y: (ox + X * S, oy - Y * S)
  fb = ImageFont.truetype(FONT_B, 24)
  fs = ImageFont.truetype(FONT, 18)
  hits = d['impact'] > 1.0

  def draw_frame(i):
    im = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(im, 'RGBA')
    x0, y0 = px(-half, half)
    x1, y1 = px(half, -half)
    dr.rectangle([x0, y0, x1, y1], outline=(90, 90, 90), width=4,
                 fill=(246, 247, 248))
    for pxy in pads[i]:
      cx, cy = px(*pxy)
      r = 0.05 * S
      dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(214, 40, 40))
    for k in range(n):
      c = COLS[k % len(COLS)]
      j0 = max(0, i - int(a.trail * hz))
      pts = [px(x[j, k], y[j, k]) for j in range(j0, i + 1, 2)]
      for q in range(1, len(pts)):
        alpha = int(40 + 200 * q / len(pts))
        dr.line([pts[q - 1], pts[q]], fill=c + (alpha,), width=3)
      X, Y, h = x[i, k], y[i, k], yaw[i, k]
      fwd = (-math.sin(h), math.cos(h))
      cx, cy = px(X, Y)
      # field of view wedge
      left = h + HALF_FOV
      right = h - HALF_FOV
      L = 0.6
      wedge = [px(X, Y), px(X - math.sin(left) * L, Y + math.cos(left) * L),
               px(X - math.sin(right) * L, Y + math.cos(right) * L)]
      dr.polygon(wedge, fill=c + (28,))
      # gaze ray
      g = gaze_at_view_t(d, i)[k]
      ang, dist = gaze_ray(float(g[0]), float(g[1]))
      gh = h + ang
      gx, gy = X - math.sin(gh) * dist, Y + math.cos(gh) * dist
      dr.line([px(X, Y), px(gx, gy)], fill=(230, 159, 0, 255), width=3)
      ex, ey = px(gx, gy)
      dr.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], outline=(230, 159, 0),
                 width=3)
      # body and heading
      r = 0.07 * S
      dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c + (255,))
      hx, hy = px(X + fwd[0] * 0.12, Y + fwd[1] * 0.12)
      dr.line([(cx, cy), (hx, hy)], fill=c + (255,), width=5)
      if hits[max(0, i - 6):i + 1, k].any():
        dr.ellipse([cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8],
                   outline=(213, 94, 0), width=4)
      e = float(d['energy'][i, k])
      bx = 30 + k * 300
      dr.text((bx, H - 52), f'robot {k + 1}', font=fs, fill=c)
      dr.rectangle([bx + 90, H - 50, bx + 270, H - 32], outline=(140, 140, 140))
      dr.rectangle([bx + 90, H - 50, bx + 90 + int(180 * e), H - 32],
                   fill=(42, 157, 75) if e > 0.3 else (200, 85, 61))
    dr.text((30, 18), a.title or str(d['run']), font=fb, fill=(20, 20, 20))
    dr.text((W - 30, 22), f't = {i / hz:5.1f} s', font=fs, fill=(60, 60, 60),
            anchor='ra')
    dr.text((620, H - 52), 'orange: gaze · wedge: view', font=fs,
            fill=(91, 100, 112))
    return im

  fps = 30
  if a.no_video:
    a.seconds = 0
  else:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
  proc = None if a.no_video else subprocess.Popen(
      [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
       '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
       '-pix_fmt', 'yuv420p', '-crf', '22', a.out], stdin=subprocess.PIPE)
  end = min(T, int(a.seconds * hz))
  frame = 0
  while True:
    i = int(round(frame * hz / fps))
    if i >= end:
      break
    im = draw_frame(i)
    proc.stdin.write(np.asarray(im).tobytes())
    if frame == int(min(20, a.seconds / 2) * fps):
      im.save(os.path.splitext(a.out)[0] + '.png')
    frame += 1
  if proc:
    proc.stdin.close()
    proc.wait()
    print('wrote', a.out)

  if a.summary:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7))
    axes = np.atleast_1d(axes)
    t = np.arange(T) / hz
    for k, ax in enumerate(axes):
      sc = ax.scatter(x[::4, k], y[::4, k], c=t[::4], cmap='viridis', s=4)
      gl = []
      for v, ti in enumerate(d['view_t'][::8]):
        g = d['gaze'][v * 8][k]
        ang, dist = gaze_ray(float(g[0]), float(g[1]))
        gh = yaw[ti, k] + ang
        gl.append((x[ti, k] - math.sin(gh) * dist, y[ti, k] + math.cos(gh) * dist))
      gl = np.array(gl)
      ax.scatter(gl[:, 0], gl[:, 1], s=6, color='#E69F00', alpha=0.4,
                 label='gaze lands')
      ax.scatter(pads[::200, :, 0].ravel(), pads[::200, :, 1].ravel(),
                 marker='s', color='#D55E00', s=60, label='charger')
      ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect('equal')
      ax.grid(color='#d5d5d2', lw=0.7)
      ax.set_title(f'robot {k + 1}: path (colour = time) and gaze', fontsize=15)
    fig.colorbar(sc, ax=axes, shrink=0.7, label='time (s)')
    axes[0].legend(loc='lower left', frameon=False, fontsize=12)
    fig.savefig(a.summary, dpi=130, facecolor='white')
    print('wrote', a.summary)


if __name__ == '__main__':
  main()
