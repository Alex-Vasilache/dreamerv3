"""Video of an arena / robot_life rollout with the real robot meshes.

Replays the recorded MuJoCo state of tools/arena_rollout.py on a video model
of the same world (robot_mujoco / arena meshes from
tools/robot/dev/fetch_spr_meshes.sh, shadows, sky) in the style of
tools/robot/dev/sim_video3d.py: 1920x1080, 30 fps, real time. Left: the arena
from a fixed oblique camera. Right, per robot: what it saw (periphery, and the
fovea where its gaze was), its energy and whether it is charging. With a
display, each phone shows the colour the robot chose.

  MUJOCO_GL=egl python tools/arena_video.py ROLL.npz OUT.mp4 --title "..." \
      [--seconds 60] [--meshes ~/.cache/spr_meshes]
"""

import argparse
import math
import os
import pathlib
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from embodied.envs import arena as arena_env  # noqa: E402
from embodied.envs import robot_mujoco  # noqa: E402

W, H = 1920, 1080
HEAD = 56                 # top bar: title (left), clock (centre)
COL_W = 448               # robot 1 panel on the left, robot 2 on the right
MAIN_W = W - 2 * COL_W    # arena view in the centre (1024 x 1024)
MAIN_X = COL_W
FPS = 30
INK, MUT, LINE, BG2 = '#1d2127', '#5b6470', '#d9dcdf', '#f4f5f6'
OK = dict(DA='#E69F00', NA='#0072B2', Ser='#009E73', ACh='#CC79A7')
FONT = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'
FONT_M = '/usr/share/fonts/dejavu/DejaVuSansMono.ttf'
IDS = [((0.12, 0.12, 0.12), '#000000', 'Robot 1'),
       ((0.0, 0.45, 0.70), '#0072B2', 'Robot 2')]


def _quat_heading(q):
  """Heading (rad, world frame) of the body +y axis (the robot's front)."""
  w, x, y, z = q
  fx = 2 * (x * y - w * z)
  fy = 1 - 2 * (x * x + z * z)
  return math.atan2(fy, fx)


def _pad_plot(fr, trail, size, fonts):
  """P (x) vs A (y) plane with a fading 2 s trail; the dot's colour and the
  side bar show D (green = dominant, pink = submissive)."""
  im = Image.new('RGB', (size, size), 'white')
  dr = ImageDraw.Draw(im)
  m = 22
  x0, y0, x1, y1 = m, 6, size - 16, size - m
  cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
  dr.rectangle([x0, y0, x1, y1], outline=LINE, fill='#fbfbfc')
  dr.line([(cx, y0), (cx, y1)], fill=LINE)
  dr.line([(x0, cy), (x1, cy)], fill=LINE)
  f = fonts['tiny']
  for txt, xx, yy, an in [('excited', x1 - 3, y0 + 2, 'ra'), ('stressed', x0 + 3, y0 + 2, 'la'),
                          ('sad', x0 + 3, y1 - 2, 'ld'), ('calm', x1 - 3, y1 - 2, 'rd')]:
    dr.text((xx, yy), txt, font=f, fill='#7d858f', anchor=an)
  # P/A/D values in fixed monospace slots under the plane (Alex 12-08: PAD
  # must read first; the neuromodulator bars are secondary).
  for j, (lab, key) in enumerate((('P', 'P'), ('A', 'A'), ('D', 'D'))):
    v = float(np.clip(fr[key], -1, 1))
    sx = 4 + j * (size - 4) / 3
    dr.text((sx, y1 + 3), lab, font=fonts['tinyb'], fill=INK)
    dr.text((sx + 15, y1 + 2), f'{v:+.1f}', font=fonts['num'], fill=INK)
  dr.text((4, cy), 'A', font=fonts['tinyb'], fill=INK, anchor='lm')
  pt = lambda p, a: (cx + p * (x1 - x0) / 2, cy - a * (y1 - y0) / 2)
  n = len(trail)
  for j in range(1, n):
    g = int(225 - 150 * j / n)
    dr.line([pt(*trail[j - 1]), pt(*trail[j])], fill=(g, g, g + 6), width=3)
  dval = float(np.clip(fr['D'], -1, 1))
  pos = np.array([0x00, 0x9E, 0x73]); neg = np.array([0xCC, 0x79, 0xA7]); mid = np.array([150, 150, 150])
  col = tuple(int(v) for v in (mid + (pos - mid) * dval if dval > 0 else mid + (neg - mid) * -dval))
  px, py = pt(float(np.clip(fr['P'], -1, 1)), float(np.clip(fr['A'], -1, 1)))
  r = 11 + 4 * dval
  dr.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=INK, width=3)
  # D bar on the right edge
  bx = x1 + 6
  dr.rectangle([bx, y0, bx + 8, y1], fill='#eef0f2')
  dy = cy - dval * (y1 - y0) / 2
  dr.rectangle([bx, min(cy, dy), bx + 8, max(cy, dy)], fill=col)
  dr.line([(bx - 1, cy), (bx + 9, cy)], fill=MUT)
  return im


def _battery(e, charging, w, h, fonts):
  im = Image.new('RGB', (w, h), 'white')
  dr = ImageDraw.Draw(im)
  bw, bh = w - 14, h - 8
  dr.rounded_rectangle([0, 4, bw, 4 + bh], radius=8, outline=INK, width=3)
  dr.rectangle([bw + 2, 4 + bh * 0.3, bw + 10, 4 + bh * 0.7], fill=INK)
  col = '#009E73' if e > 0.5 else ('#E69F00' if e > 0.25 else '#D55E00')
  fill_w = int((bw - 10) * float(np.clip(e, 0, 1)))
  if fill_w > 0:
    dr.rounded_rectangle([5, 9, 5 + fill_w, bh - 1], radius=5, fill=col)
  txt = f'{100 * e:3.0f}%' + ('  \u26a1' if charging else '')
  dr.text((bw / 2, 4 + bh / 2), txt, font=fonts['valb'], fill=INK, anchor='mm')
  return im



def _reward_plot(hist, w, h, fonts, scale=0.02, hz=65.0):
  """Immediate reward strip: last few seconds, newest on the right.

  Signed square-root scale so both the small per-step energy drain and
  the larger charging / impact spikes are visible; bars above zero in
  green, below in vermilion; current value in a fixed monospace slot."""
  im = Image.new('RGB', (w, h), 'white')
  dr = ImageDraw.Draw(im)
  k = max(1, int(0.25 * hz))
  r_now = float(np.mean(hist[-k:])) * hz if len(hist) else 0.0   # reward per second
  dr.text((0, 0), 'reward / s', font=fonts['tiny'], fill=MUT)
  dr.text((w - 2, 0), f'{r_now:+6.2f}', font=fonts['num'],
          fill='#009E73' if r_now > 0.005 else ('#D55E00' if r_now < -0.005 else INK), anchor='ra')
  y0, y1 = 20, h - 2
  cy = (y0 + y1) / 2
  half = (y1 - y0) / 2
  dr.rectangle([0, y0, w - 1, y1], fill=BG2)
  n = len(hist)
  if n:
    edges = np.linspace(0, n, w + 1).astype(int)
    for c in range(w):
      seg = hist[edges[c]:max(edges[c + 1], edges[c] + 1)]
      if not len(seg):
        continue
      v = float(seg[np.argmax(np.abs(seg))])
      m = math.copysign(math.sqrt(min(abs(v) / scale, 1.0)), v) * half
      if abs(m) < 0.5:
        continue
      dr.line([(c, cy), (c, cy - m)], fill='#009E73' if v > 0 else '#D55E00', width=2)
  dr.line([(0, cy), (w - 1, cy)], fill=MUT)
  return im

def _tilt_gauge(theta, lo, hi, w, h, fonts):
  """Side view: the wheel, the body as a needle at the true tilt angle, the
  floor-contact limits as red ticks and an upright band (+-4 deg) in green."""
  im = Image.new('RGB', (w, h), 'white')
  dr = ImageDraw.Draw(im)
  cx, cy = w / 2, h - 46
  R = min(cy - 8, w / 2 - 12)
  def ray(a, r0, r1, **kw):
    sa, ca = math.sin(a), math.cos(a)
    dr.line([(cx + r0 * sa, cy - r0 * ca), (cx + r1 * sa, cy - r1 * ca)], **kw)
  dr.pieslice([cx - R, cy - R, cx + R, cy + R], -90 + math.degrees(lo), -90 + math.degrees(hi),
              fill='#f1f2f4')
  dr.pieslice([cx - R, cy - R, cx + R, cy + R], -90 - 4, -90 + 4, fill='#cdeee0')
  for a in (lo, hi):
    ray(a, 0, R, fill='#D55E00', width=3)
  th = float(np.clip(theta, lo, hi))
  ray(th, 0, R * 0.95, fill=INK, width=8)
  dr.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill='#2b2f36')
  dr.line([(8, cy + 14), (w - 8, cy + 14)], fill=LINE, width=2)
  dr.text((cx, cy + 20), f'tilt {math.degrees(theta):+5.1f}\u00b0', font=fonts['valb'], fill=INK,
          anchor='ma')
  dr.text((w - 6, cy + 2), 'front', font=fonts['tiny'], fill=MUT, anchor='rd')
  dr.text((6, cy + 2), 'back', font=fonts['tiny'], fill=MUT, anchor='ld')
  return im


def main():
  p = argparse.ArgumentParser()
  p.add_argument('roll')
  p.add_argument('out')
  p.add_argument('--title', default='')
  p.add_argument('--seconds', type=float, default=60.0)
  p.add_argument('--start', type=float, default=0.0)
  p.add_argument('--meshes', default=os.path.expanduser('~/.cache/spr_meshes'))
  p.add_argument('--ffmpeg', default='')
  p.add_argument('--faces', default='/work/DoyaU/vasilache/work/affect_scratch/facegrid',
                 help='face renders from tools/robot/face/render_faces.py, '
                      'named v{P}_a{a}_d{D}_p{pain}.png')
  p.add_argument('--no_eye_gaze', action='store_true')
  a = p.parse_args()
  no_eye_gaze = a.no_eye_gaze
  if not a.ffmpeg:
    import imageio_ffmpeg
    a.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
  d = dict(np.load(a.roll, allow_pickle=True))
  suite = str(d['suite'])
  n = int(d['robots'])
  hz = float(d['hz'])
  half = float(d['half'])
  display_on = bool(d['display_on'])
  if suite == 'arena':
    pads = d['mocap'].shape[1]
    xml = arena_env.world_xml(n, half, pads, arena_env.CARPET, 4.16e-4,
                              vis=[IDS[k][0] for k in range(n)],
                              meshdir=a.meshes, faces=True,
                              cam_fov=float(d.get('cam_fov', 70.0)),
                              body=str(d.get('body', 'v1')))
  else:
    xml = robot_mujoco.model_xml(
        bumper_back=-float(d['bumper_lo']), bumper_front=float(d['bumper_hi']),
        visual=IDS[0][0], meshdir=a.meshes, walls=half, life=True)
  model = mujoco.MjModel.from_xml_string(xml)
  data = mujoco.MjData(model)
  # Video only: darker floor tiles, so the light-grey robots stand out (the
  # robots' own cameras keep the light floor they were trained on).
  for g in range(model.ngeom):
    sz = model.geom_size[g]
    if (model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and abs(sz[0] - 0.25) < 1e-6
        and abs(sz[1] - 0.25) < 1e-6 and sz[2] < 0.001):
      light = model.geom_rgba[g, 0] > 0.8
      model.geom_rgba[g, :3] = (0.40, 0.44, 0.47) if light else (0.30, 0.34, 0.37)
  assert model.nq == d['qpos'].shape[1], (model.nq, d['qpos'].shape)
  phone_geoms = [g for g in range(model.ngeom)
                 if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and model.mesh(model.geom_dataid[g]).name == 'spr_phone']
  main_h = H - HEAD
  renderer = mujoco.Renderer(model, main_h, MAIN_W)
  view = mujoco.MjvCamera()
  view.type = mujoco.mjtCamera.mjCAMERA_FREE
  view.lookat[:] = (0.0, -0.08, 0.0)
  view.distance = 2.1 * half + 0.45
  view.azimuth, view.elevation = 90.0, -62.0
  CW, CH = COL_W - 32, 350
  renderer_c = mujoco.Renderer(model, CH, CW)
  close = mujoco.MjvCamera()
  close.type = mujoco.mjtCamera.mjCAMERA_FREE
  close.distance, close.elevation = 0.42, -8.0
  free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
  robot_qpos = [int(model.jnt_qposadr[j]) for j in free][:n]
  heading = [None] * n
  body = arena_env.BODIES[str(d.get('body', 'v1'))] if suite == 'arena' else dict(lo=-0.12, hi=0.161)

  feel = None
  face_cache = {}
  # Draw faces whenever the rollout has the neuromodulator inputs, even if the
  # value is still exactly 0 (fresh agents; Alex 12-02: HRL clips had no eyes).
  if 'nm_value' in d:
    from embodied.core import feelings
    feel = feelings.series(d, n, hz)
    grid = []
    for fn in os.listdir(a.faces):
      if fn.endswith('.png'):
        parts = {x[0]: float(x[1:]) for x in fn[:-4].split('_')}
        key = tuple(parts[c] for c in 'vadp')
        grid.append((key, os.path.join(a.faces, fn)))
    keys = np.array([g[0] for g in grid])

    def face_for(fr):
      q = np.array([fr['face_v'], fr['face_a'], fr['face_d'],
                    0.8 if fr['face_p'] > 0.35 else 0.0])
      j = int(np.argmin((((keys - q) * [1, 1.5, 1, 3]) ** 2).sum(1)))
      if j not in face_cache:
        img = Image.open(grid[j][1]).convert('RGB')
        face_cache[j] = img.crop((40, 40, 440, 260)).resize((230, 126))
      return face_cache[j]
  f_title = ImageFont.truetype(FONT, 36)
  f_clock = ImageFont.truetype(FONT, 24)
  f_label = ImageFont.truetype(FONT_B, 30)
  f_small = ImageFont.truetype(FONT, 20)
  f_info = ImageFont.truetype(FONT_M, 24)
  f_pad = ImageFont.truetype(FONT_M, 18)
  fonts = dict(tiny=ImageFont.truetype(FONT, 14), tinyb=ImageFont.truetype(FONT_B, 15),
               valb=ImageFont.truetype(FONT_B, 20), lab=ImageFont.truetype(FONT, 16),
               head=ImageFont.truetype(FONT_B, 28), num=ImageFont.truetype(FONT_M, 16))
  trails = [[] for _ in range(n)]
  title = a.title or str(d['run'])
  sub = f'{d["run"]} at {int(d["step"]) / 1e6:.2f} M steps'

  ffmpeg = subprocess.Popen(
      [a.ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
       '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', a.out],
      stdin=subprocess.PIPE)
  view_t = d['view_t']
  T = d['qpos'].shape[0]
  i0 = int(a.start * hz)
  i1 = min(T, i0 + int(a.seconds * hz))
  stride = hz / FPS
  still = None
  frame = 0
  shown = {}
  while True:
    i = int(round(i0 + frame * stride))
    if i >= i1:
      break
    data.qpos[:] = d['qpos'][i]
    data.mocap_pos[:] = d['mocap'][i]
    if display_on:
      for k, g in enumerate(phone_geoms[:n]):
        model.geom_rgba[g, :3] = d['display'][i][k]
    mujoco.mj_forward(model, data)
    if suite == 'arena' and feel is not None:
      # Each robot's face on its phone screen, from its feelings readout.
      for k in range(n):
        fr = feel[k][i]
        tex = arena_env.face_texture(fr['face_v'], fr['face_a'], fr['face_d'],
                                     fr['face_p'])
        if 'gaze' in d and not no_eye_gaze:
          # The drawn eyes look where the gaze looks (parallax-corrected).
          vi = max(0, int(np.searchsorted(d['view_t'], i, side='right')) - 1)
          shift = arena_env.gaze_eye_shift(d['gaze'][vi][k], half_fov=math.radians(
              float(d.get('cam_fov', 70.0)) / 2))
          key = (id(tex), shift)
          if shown.get(k) != key:
            tex = arena_env.shift_texture(tex, *shift)
        else:
          key = id(tex)
        if shown.get(k) != key:
          tid = model.texture(f'face{k}').id
          adr = model.tex_adr[tid]
          model.tex_data[adr:adr + tex.size] = tex[::-1, ::-1].reshape(-1)
          for rr in (renderer, renderer_c):
            mujoco.mjr_uploadTexture(model, rr._mjr_context, tid)
          shown[k] = key
    renderer.update_scene(data, camera=view)
    canvas = Image.new('RGB', (W, H), 'white')
    canvas.paste(Image.fromarray(renderer.render()), (MAIN_X, HEAD))
    draw = ImageDraw.Draw(canvas)
    if a.title.strip():
      draw.text((MAIN_X + 12, 14), a.title, font=fonts['valb'], fill=INK)
    draw.text((W / 2, 28), f't = {i / hz:5.1f} s', font=f_clock, fill='#404040', anchor='mm')
    draw.text((W / 2 + 120, 28), f'{int(d["step"]) / 1e6:.2f} M steps', font=fonts['tiny'],
              fill=MUT, anchor='lm')
    v = int(np.searchsorted(view_t, i, side='right') - 1)
    for k in range(n):
      rgb, hexc, name = IDS[k]
      x0 = 0 if k == 0 else W - COL_W
      px = x0 + 16
      draw.rectangle([x0, 0, x0 + COL_W - 1, H], fill='white')
      draw.rectangle([x0, 0, x0 + COL_W - 1, 6], fill=hexc)
      side = 'heard on the left' if k == 0 else 'heard on the right'
      draw.text((px, 16), name, font=fonts['head'], fill=hexc)
      draw.text((x0 + COL_W - 16, 26), side, font=fonts['tiny'], fill=MUT, anchor='rm')
      # Front close-up: camera in front of the robot, so its face is visible.
      q = robot_qpos[k]
      hd = _quat_heading(data.qpos[q + 3:q + 7])
      if heading[k] is None:
        heading[k] = hd
      else:
        dh = (hd - heading[k] + math.pi) % (2 * math.pi) - math.pi
        heading[k] += 0.25 * dh
      close.lookat[:] = (data.qpos[q], data.qpos[q + 1], 0.075)
      close.azimuth = math.degrees(heading[k]) + 180.0
      renderer_c.update_scene(data, camera=close)
      y = 58
      canvas.paste(Image.fromarray(renderer_c.render()), (px, y))
      draw.rectangle([px, y, px + CW - 1, y + CH - 1], outline=hexc, width=3)
      if d['charging'][i][k] > 0:
        draw.rounded_rectangle([px + 10, y + 10, px + 128, y + 38], radius=12, fill='#009E73')
        draw.text((px + 69, y + 24), 'charging', font=fonts['tinyb'], fill='white', anchor='mm')
      y += CH + 14
      # What it sees: retina (agent input) and camera with the gaze box.
      size = (CW - 12) // 2
      if 'eye' in d:
        first = Image.fromarray(d['eye'][v][k]).resize((size, size), Image.NEAREST)
        second = Image.fromarray(d['cam'][v][k]).resize((size, size), Image.BILINEAR)
        cd = ImageDraw.Draw(second)
        g = d['gaze'][v][k]
        gx, gy = size / 2 * (1 + g[0]), size / 2 * (1 - g[1])
        # The retina is a square warp around the gaze point: sharp inside
        # +-eye_fovea camera px, out to +-eye_reach px (Alex 12-02: show both).
        frame_px = float(d.get('eye_render', d['cam'].shape[2]))
        # older rollouts lack eye_*: 96 px frame = round-1 eye (8, 48), 192 = (4, 96)
        dfov, dreach = (4, 96) if frame_px >= 192 else (8, 48)
        fpx = float(d.get('eye_fovea', dfov)) / frame_px * size
        rpx = float(d.get('eye_reach', dreach)) / frame_px * size
        cd.rectangle([gx - rpx, gy - rpx, gx + rpx, gy + rpx], outline='#E69F00', width=2)
        cd.rectangle([gx - fpx, gy - fpx, gx + fpx, gy + fpx], outline='#D55E00', width=2)
        cd.line([(gx - 4, gy), (gx + 4, gy)], fill='#D55E00'); cd.line([(gx, gy - 4), (gx, gy + 4)], fill='#D55E00')
        labels = ('what it sees (retina)', 'camera: retina span, fovea')
      else:
        first = Image.fromarray(d['periphery'][v][k]).resize((size, size), Image.NEAREST)
        second = Image.fromarray(d['fovea'][v][k]).resize((size, size), Image.NEAREST)
        labels = ('periphery', 'fovea (gaze)')
      canvas.paste(first, (px, y)); canvas.paste(second, (px + size + 12, y))
      draw.rectangle([px, y, px + size - 1, y + size - 1], outline=LINE)
      draw.rectangle([px + size + 12, y, px + 2 * size + 11, y + size - 1], outline=LINE)
      draw.text((px, y + size + 4), labels[0], font=fonts['tiny'], fill=MUT)
      draw.text((px + size + 12, y + size + 4), labels[1], font=fonts['tiny'], fill=MUT)
      y += size + 30
      if feel is not None:
        fr = feel[k][i]
        trails[k].append((float(np.clip(fr['P'], -1, 1)), float(np.clip(fr['A'], -1, 1))))
        trails[k] = trails[k][-int(2 * FPS):]
        canvas.paste(_pad_plot(fr, trails[k], size, fonts), (px, y))
        # face (crisp) + neuromodulator bars
        fx = px + size + 12
        pf = face_for(fr)
        if 'gaze' in d and not no_eye_gaze:
          vi = max(0, int(np.searchsorted(d['view_t'], i, side='right')) - 1)
          sx, sy = arena_env.gaze_eye_shift(d['gaze'][vi][k], half_fov=math.radians(
              float(d.get('cam_fov', 70.0)) / 2))
          if 'tw' not in face_cache:
            face_cache['tw'] = arena_env.face_texture(0.0, 0.45, 0.0, 0.0).shape[1]
          sc = pf.size[0] / float(face_cache['tw'])
          pf = Image.fromarray(arena_env.shift_texture(
              np.asarray(pf), int(round(sx * sc)), int(round(sy * sc))))
        pfw = size
        pf = pf.resize((pfw, int(pfw * pf.size[1] / pf.size[0])))
        canvas.paste(pf, (fx, y))
        by = y + pf.size[1] + 10
        for row, (lab, key) in enumerate((('DA', 'dopamine'), ('NA', 'noradrenaline'),
                                          ('Ser', 'serotonin'), ('ACh', 'acetylcholine'))):
          ry = by + row * 22
          soft = '#' + ''.join(f'{int(255 - 0.55 * (255 - int(OK[lab][q:q + 2], 16))):02x}'
                               for q in (1, 3, 5))
          draw.text((fx, ry + 1), lab, font=fonts['tiny'], fill=MUT)
          draw.rectangle([fx + 42, ry + 7, fx + size - 4, ry + 13], fill='#f1f2f4')
          draw.rectangle([fx + 42, ry + 7, fx + 42 + int((size - 46) * float(fr[key])), ry + 13],
                         fill=soft)
        y += size + 16
        # P/A/D equations on one line (Alex 12-08): three equal slots across the
        # panel, each centred, with thin rules between them; terms in bar colours.
        eqs = ((('P', INK), (' = ', MUT), ('DA', OK['DA']), (' \u2212 0.3 ', MUT), ('NA', OK['NA'])),
               (('A', INK), (' = ', MUT), ('NA', OK['NA']), (' + 0.3 ', MUT), ('ACh', OK['ACh'])),
               (('D', INK), (' = ', MUT), ('Ser', OK['Ser'])))
        span = 2 * size + 12
        fnts = [[fonts['tinyb'] if col != MUT else fonts['tiny'] for _, col in eq] for eq in eqs]
        wids = [sum(draw.textlength(t, font=f) for (t, _), f in zip(eq, fn))
                for eq, fn in zip(eqs, fnts)]
        pad = (span - sum(wids)) / 3          # equal free space around each one
        sx = px
        for q, (eq, fn, wid) in enumerate(zip(eqs, fnts, wids)):
          if q:
            draw.line([(sx, y + 8), (sx, y + 28)], fill=MUT, width=2)
          ex = sx + pad / 2
          for (tok, col), f in zip(eq, fn):
            draw.text((ex, y + 10), tok, font=f, fill=col)
            ex += draw.textlength(tok, font=f)
          sx += wid + pad
        y += 26
      e = float(d['energy'][i][k])
      canvas.paste(_battery(e, d['charging'][i][k] > 0, size, 70, fonts), (px, y + 40))
      draw.text((px, y + 16), 'energy', font=fonts['tiny'], fill=MUT)
      if 'reward' in d:
        rh = H - (y + 120) - 8
        if rh > 40:
          lo_i = max(0, i - int(4 * hz) + 1)
          canvas.paste(_reward_plot(np.asarray(d['reward'][lo_i:i + 1, k], np.float32), size, rh,
                                    fonts, hz=hz), (px, y + 120))
      canvas.paste(_tilt_gauge(float(d['theta'][i][k]), body['lo'], body['hi'], size,
                               min(190, H - y - 8), fonts), (px + size + 12, y))
      draw.line([(x0 + (COL_W - 1 if k == 0 else 0), 0), (x0 + (COL_W - 1 if k == 0 else 0), H)],
                fill=LINE, width=2)
    ffmpeg.stdin.write(np.asarray(canvas).tobytes())
    if frame == int(min(10.0, a.seconds / 2) * FPS):
      still = canvas.copy()
    frame += 1
  ffmpeg.stdin.close()
  ffmpeg.wait()
  if still is not None:
    still.save(a.out.rsplit('.', 1)[0] + '.png')
  print('wrote', a.out)


if __name__ == '__main__':
  main()
