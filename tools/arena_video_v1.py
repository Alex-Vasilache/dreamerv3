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
HEAD = 104
MAIN_W = 1240
FPS = 30
FONT = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'
FONT_M = '/usr/share/fonts/dejavu/DejaVuSansMono.ttf'
IDS = [((0.12, 0.12, 0.12), '#000000', 'Robot 1'),
       ((0.0, 0.45, 0.70), '#0072B2', 'Robot 2')]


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
  view.lookat[:] = (0.0, -0.05, 0.0)
  view.distance = 2.35 * half + 0.3
  view.azimuth, view.elevation = 90.0, -58.0
  CW, CH = 380, 260
  renderer_c = mujoco.Renderer(model, CH, CW)
  close = mujoco.MjvCamera()
  close.type = mujoco.mjtCamera.mjCAMERA_FREE
  close.distance, close.azimuth, close.elevation = 0.75, 60.0, -25.0
  free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
  robot_qpos = [int(model.jnt_qposadr[j]) for j in free][:n]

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
    canvas.paste(Image.fromarray(renderer.render()), (0, HEAD))
    # A close-up that follows each robot, inset in the arena view.
    for k in range(n):
      q = robot_qpos[k]
      close.lookat[:] = (data.qpos[q], data.qpos[q + 1], 0.07)
      renderer_c.update_scene(data, camera=close)
      inset = Image.fromarray(renderer_c.render())
      ix = 16 if k == 0 else MAIN_W - CW - 16
      iy = H - CH - 16
      canvas.paste(inset, (ix, iy))
      dr0 = ImageDraw.Draw(canvas)
      dr0.rectangle([ix, iy, ix + CW - 1, iy + CH - 1], outline=IDS[k][1], width=4)
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 18), title, font=f_title, fill='black')
    draw.text((32, 64), sub, font=f_small, fill='#5b6470')
    draw.text((W - 32, 24), f't = {i / hz:5.1f} s', font=f_clock,
              fill='#404040', anchor='ra')
    v = int(np.searchsorted(view_t, i, side='right') - 1)
    col_x = MAIN_W + 24
    block = (H - HEAD) // max(n, 1)
    for k in range(n):
      y0 = HEAD + 8 + k * block
      rgb, hexc, name = IDS[k]
      draw.text((col_x, y0), name, font=f_label, fill=hexc)
      if display_on:
        c = tuple(int(255 * x) for x in d['display'][i][k])
        draw.rectangle([col_x + 170, y0 + 6, col_x + 200, y0 + 32],
                       fill=c, outline='#888888')
        draw.text((col_x + 210, y0 + 8), 'display', font=f_small,
                  fill='#5b6470')
      size = 190
      yy = y0 + 44
      if 'eye' in d:
        first = Image.fromarray(d['eye'][v][k]).resize((size, size),
                                                      Image.NEAREST)
        second = Image.fromarray(d['cam'][v][k]).resize((size, size),
                                                       Image.BILINEAR)
        cd = ImageDraw.Draw(second)
        g = d['gaze'][v][k]
        gx, gy = size / 2 * (1 + g[0]), size / 2 * (1 - g[1])
        fw = size * 16 / 96 / 2
        cd.rectangle([gx - fw, gy - fw, gx + fw, gy + fw], outline='#E69F00',
                     width=2)
        labels = ('sees (retina)', 'camera, gaze')
      else:
        first = Image.fromarray(d['periphery'][v][k]).resize((size, size),
                                                            Image.NEAREST)
        second = Image.fromarray(d['fovea'][v][k]).resize((size, size),
                                                         Image.NEAREST)
        labels = ('periphery', 'fovea (gaze)')
      canvas.paste(first, (col_x, yy))
      canvas.paste(second, (col_x + size + 8, yy))
      draw.text((col_x, yy + size + 2), labels[0], font=f_small, fill='#5b6470')
      draw.text((col_x + size + 8, yy + size + 2), labels[1], font=f_small,
                fill='#5b6470')
      fx = col_x + 2 * size + 18
      if feel is not None:
        fr = feel[k][i]
        pf = face_for(fr)
        if 'gaze' in d and not no_eye_gaze:
          # Same gaze-following eyes as on the phone screen (Alex 12-01),
          # the texture shift scaled from the screen texture to the panel.
          vi = max(0, int(np.searchsorted(d['view_t'], i, side='right')) - 1)
          sx, sy = arena_env.gaze_eye_shift(d['gaze'][vi][k], half_fov=math.radians(
              float(d.get('cam_fov', 70.0)) / 2))
          if 'tw' not in face_cache:
            face_cache['tw'] = arena_env.face_texture(0.0, 0.45, 0.0, 0.0).shape[1]
          # the texture and the panel both show the same 400 px crop
          sc = pf.size[0] / float(face_cache['tw'])
          pf = Image.fromarray(arena_env.shift_texture(
              np.asarray(pf), int(round(sx * sc)), int(round(sy * sc))))
        canvas.paste(pf, (fx, yy))
        # Fixed slots, monospace, so the numbers do not jump around.
        for j, ax in enumerate('PAD'):
          draw.text((fx + j * 78, yy + 150), f"{ax}{fr[ax]:+.2f}",
                    font=f_pad, fill='#5b6470')
      e = float(d['energy'][i][k])
      by = yy + size + 30
      bw = 2 * size + 8
      draw.rectangle([col_x, by, col_x + bw, by + 18], outline='#888888',
                     fill='#f0f1f2')
      draw.rectangle([col_x, by, col_x + int(bw * e), by + 18],
                     fill='#2a9d4b' if e > 0.3 else '#c8553d')
      state = 'charging' if d['charging'][i][k] > 0 else ''
      tilt = math.degrees(float(d['theta'][i][k]))
      draw.text((col_x, by + 22),
                f'energy {100 * e:3.0f}%  tilt {tilt:+5.1f}°  {state}',
                font=f_info, fill='#202020')
      if feel is not None:
        bx = fx
        for row, (lab, key, colr) in enumerate((
            ('5-HT', 'serotonin', '#555555'), ('DA', 'dopamine', '#E69F00'),
            ('NA', 'noradrenaline', '#0072B2'))):
          ry = by + row * 20
          draw.text((bx, ry), lab, font=f_small, fill=colr)
          draw.rectangle([bx + 50, ry + 4, bx + 200, ry + 16], fill='#eef0f2')
          draw.rectangle([bx + 50, ry + 4, bx + 50 + int(150 * fr[key]),
                          ry + 16], fill=colr)
    draw.line([(MAIN_W + 8, HEAD), (MAIN_W + 8, H)], fill='#d5d5d2', width=3)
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
