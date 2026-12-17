"""Decode goal codes of an Ant Maze run into images (static version of the goal demo).

Writes two mosaics per milestone, in the goal demo's layout:
  sweep:  rows = the 8 goal-code blocks, columns = class 0..7 of that block, all
          other blocks held at a base code (the middle of the line, 3.5).
  random: 32 random goal codes, as the manager might pick them.
Same render path as Agent.report: code -> goal_dec -> deter -> prior -> image decoder.

  bash -lc 'source source_dreamerv3_env.sh; cd code/dreamerv3; \
    python tools/goal_demo/antmaze_goals.py <run basename> <step> [<step> ...]'
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs as runsmod  # noqa: E402

RUN = sys.argv[1]
STEPS = sys.argv[2:] or ['000003000000']
TASK = 'loconav_ant_maze_m' if 'ant_maze_m' in RUN else 'loconav_ant_maze_s'
runsmod.RUNS[TASK] = {'ours': (RUN, 0.0)}
runsmod.ARM_LABELS['ours'] = 'our agent'
runsmod.TASK_LABELS[TASK] = TASK
OUT = '/work/DoyaU/vasilache/work/collapse_figs/antmaze_goals'
os.makedirs(OUT, exist_ok=True)

import render_core as rc  # noqa: E402
from pngutil import encode_png, montage  # noqa: E402

for step in STEPS:
  runsmod.RUNS[TASK]['ours'] = (RUN, 0.0, step)
  r = rc.GoalRenderer(TASK, 'ours')
  L, C = r.blocks, r.classes
  base = np.full((L,), (C - 1) / 2, np.float32)
  codes = []
  for b in range(L):
    for c in range(C):
      x = base.copy(); x[b] = c; codes.append(x)
  img, _ = r.render(np.stack(codes))
  tag = f'{RUN.split("_")[0]}_{int(step) // 1000}k'
  with open(f'{OUT}/{tag}_sweep.png', 'wb') as f:
    f.write(encode_png(montage(list(img), cols=C, scale=2)))
  rng = np.random.RandomState(0)
  rnd = rng.randint(0, C, (32, L)).astype(np.float32)
  img, _ = r.render(rnd)
  with open(f'{OUT}/{tag}_random.png', 'wb') as f:
    f.write(encode_png(montage(list(img), cols=8, scale=2)))
  print(f'{OUT}/{tag}_sweep.png', f'{OUT}/{tag}_random.png', flush=True)
