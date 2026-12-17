"""Job lists for the 2026-12 Christmas-break finals (docs/FINALS_PLAN.md).

Row format is run_benchmark's: CONFIG TASK SEED EXP_TAG [BLOCKS...].
Rows are seed-major, so every task has a seed 0 first. h3000+ is reserved for
this batch (h2201+ belongs to the jumpy session).
"""
import os

OUT = os.path.join(os.path.dirname(__file__), '../../sbatch')
OURS = ('director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even '
        'goal_hold_reach goal_hold_done goal_hold_cap8 goal_hold_realsw '
        'pubmatch replay_mgrtd replay_is06')
ARMS = {
    'dv3': ('dreamerv3', 'pubmatch'),
    'og': ('director', 'director_og pubmatch'),
    'ours100': ('director', OURS),
    'ours800': ('director', OURS + ' mgr_h800'),
}
MAZE = ['loconav_ant_maze_m', 'loconav_ant_maze_l', 'loconav_ant_maze_xl']
DMC = ['dmc_reacher_hard', 'dmc_pendulum_swingup', 'dmc_quadruped_run',
       'dmc_walker_run']
ATARI = ['atari_breakout', 'atari_montezuma_revenge']
OLD_DMC = ['dmc_cartpole_swingup', 'dmc_cheetah_run', 'dmc_hopper_hop']
PIN = ['pinpad_six', 'pinpad_five', 'pinpad_four']
NEW = ['crafter_reward'] + DMC
LATE = range(5, 10)
counter = [3000]


def write(name, arm, tasks, seeds):
  cfg, blocks = ARMS[arm]
  lines = []
  first = counter[0]
  for seed in seeds:
    for task in tasks:
      extra = ' dir_atari' if task.startswith('atari') else (
          ' steps8m' if task.endswith('maze_xl') else '')
      lines.append(f'{cfg} {task} {seed} h{counter[0]} {blocks}{extra}')
      counter[0] += 1
  with open(f'{OUT}/break_{name}.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')
  print(f'break_{name}.txt {len(lines)} rows h{first}-h{counter[0] - 1}')


S5 = range(5)
# V100
write('dv3_maze', 'dv3', MAZE, S5)
write('dv3_rest', 'dv3', ATARI + NEW, S5)
write('dv3_late_maze', 'dv3', MAZE, LATE)
write('dv3_late_rest', 'dv3', NEW + PIN + OLD_DMC, LATE)
# A100, Director. OLD_DMC is rerun because its worker-entropy normalization was
# fixed on 12-16 (continuous actions only; the old pin pad runs stand).
write('og_mazem', 'og', MAZE[:1], S5)
write('og_mazelxl', 'og', MAZE[1:], S5)
write('og_rest', 'og', NEW + OLD_DMC, S5)
write('og_atari', 'og', ATARI, S5)
# A100, ours. Both horizons are written; only one is ever submitted, so they
# share h numbers. Maze M seeds 0-3 are h2038-h2045 (horizon test).
start = counter[0]
for h in ('100', '800'):
  counter[0] = start
  arm = 'ours' + h
  write(arm + '_mazem', arm, MAZE[:1], [4])
  write(arm + '_mazelxl', arm, MAZE[1:], S5)
  write(arm + '_rest', arm, NEW, S5)
  write(arm + '_atari', arm, ATARI, S5)
  write(arm + '_old', arm, PIN + OLD_DMC, S5)  # submitted only for 800
