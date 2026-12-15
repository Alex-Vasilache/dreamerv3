"""Demo video of the gaze-centred retina (embodied/envs/retina.py).

One robot stands in the arena looking toward the charger, with the other
robot nearby. Its gaze sweeps over the camera frame (a slow figure eight,
then a turn of the robot in place). Left: the arena. Middle: the robot's
camera (96 px) with the fovea box (sharp, 1:1) and the reach box (what the
retina covers). Right: the retina image the robot actually gets (48 px).

  MUJOCO_GL=egl python tools/retina_demo.py OUT.mp4 [--meshes ~/.cache/spr_meshes]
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
from embodied.envs.retina import Retina  # noqa: E402

W, H, FPS = 1920, 1080, 30
FONT = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'


def place(world, k, xy, yaw):
  q = world.bot[k]['qpos']
  world.data.qpos[q:q + 3] = (xy[0], xy[1], 0.045)
  world.data.qpos[q + 3:q + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('out')
  p.add_argument('--meshes', default=os.path.expanduser('~/.cache/spr_meshes'))
  a = p.parse_args()
  import imageio_ffmpeg
  ff = imageio_ffmpeg.get_ffmpeg_exe()
  cfg = dict(hz=65.0, half=1.0, charger='exclusive', display=False,
             energy0=1.0, drain_s=120, charge_s=3, charge_max_s=6,
             charger_r=0.15, still=0.15, place_min=0.5, pad_gap=0.35, solo=0,
             k=10, death=0, balance=0, balance_gate=2, render=96, cam_every=1,
             meshes=os.path.expanduser('~/.cache/spr_meshes_lo'))
  world = arena_env.World(2, cfg, seed=0)
  retina = Retina()
  vis = mujoco.MjModel.from_xml_string(arena_env.world_xml(
      2, 1.0, 1, arena_env.CARPET, 4.16e-4,
      vis=[(0.12, 0.12, 0.12), (0.0, 0.45, 0.70)], meshdir=a.meshes))
  vdata = mujoco.MjData(vis)
  top = mujoco.Renderer(vis, 720, 720)
  view = mujoco.MjvCamera()
  view.type = mujoco.mjtCamera.mjCAMERA_FREE
  view.lookat[:] = (0, -0.1, 0)
  view.distance, view.azimuth, view.elevation = 2.6, 90.0, -60.0

  world.pads_xy = [np.array([0.25, 0.55])]
  world.data.mocap_pos[world.pad_mocap[0], :2] = world.pads_xy[0]
  place(world, 1, (-0.35, 0.45), math.radians(-120))
  f_t = ImageFont.truetype(FONT_B, 34)
  f = ImageFont.truetype(FONT, 22)
  proc = subprocess.Popen(
      [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
       '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
       '-pix_fmt', 'yuv420p', '-crf', '20', a.out], stdin=subprocess.PIPE)
  n1, n2 = 12 * FPS, 8 * FPS
  for i in range(n1 + n2):
    if i < n1:
      s = 2 * math.pi * i / n1
      gaze = np.array([0.85 * math.sin(s), 0.6 * math.sin(2 * s)])
      yaw = 0.0
    else:
      s = (i - n1) / n2
      gaze = np.array([0.0, -0.2])
      yaw = math.radians(-60 + 120 * s)
    place(world, 0, (0.0, -0.45), yaw)
    mujoco.mj_forward(world.model, world.data)
    world._render(0)
    cam = world.frames[0]
    eye = retina(cam, gaze)
    vdata.qpos[:] = world.data.qpos
    vdata.mocap_pos[:] = world.data.mocap_pos
    mujoco.mj_forward(vis, vdata)
    top.update_scene(vdata, camera=view)
    canvas = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((40, 24), 'The retina: one gaze-centred image, sharp in the middle, '
            'coarse at the edges', font=f_t, fill='black')
    canvas.paste(Image.fromarray(top.render()), (20, 150))
    dr.text((20, 880), 'Arena (robot 1, black, is the one looking)', font=f,
            fill='#5b6470')
    size = 560
    cimg = Image.fromarray(cam).resize((size, size), Image.NEAREST)
    cd = ImageDraw.Draw(cimg)
    gx, gy = size / 2 * (1 + gaze[0]), size / 2 * (1 - gaze[1])
    k = size / 96
    fb, rb = retina.fovea * k, retina.reach * k
    cd.rectangle([gx - rb, gy - rb, gx + rb, gy + rb], outline='#0072B2',
                 width=3)
    cd.rectangle([gx - fb, gy - fb, gx + fb, gy + fb], outline='#E69F00',
                 width=4)
    canvas.paste(cimg, (770, 200))
    dr.text((770, 150), 'Camera, 96 px', font=f_t, fill='black')
    dr.text((770, 770), 'orange: fovea, 1 camera px per retina px', font=f,
            fill='#b07000')
    dr.text((770, 800), 'blue: reach, coarser toward the edge (3.5 px per px)',
            font=f, fill='#0072B2')
    eimg = Image.fromarray(eye).resize((size, size), Image.NEAREST)
    canvas.paste(eimg, (1350, 200))
    dr.text((1350, 150), 'What the robot gets, 48 px', font=f_t, fill='black')
    dr.text((1350, 770), f'gaze x {gaze[0]:+.2f}  y {gaze[1]:+.2f}', font=f,
            fill='#404040')
    phase = ('gaze sweeps, body still' if i < n1 else
             'gaze fixed, body turns in place')
    dr.text((1350, 800), phase, font=f, fill='#404040')
    proc.stdin.write(np.asarray(canvas).tobytes())
    if i == n1 // 8:
      canvas.save(a.out.rsplit('.', 1)[0] + '.png')
  proc.stdin.close()
  proc.wait()
  print('wrote', a.out)


if __name__ == '__main__':
  main()
