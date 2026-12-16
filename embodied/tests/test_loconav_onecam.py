"""Fix 2 of the 2026-12-16 ant maze bug hunt (block `fix_loconav_onecam`):
the ant camera must reach the agent once, as in TF Director."""
import os

import numpy as np
import pytest

os.environ.setdefault('MUJOCO_GL', 'egl')
pytest.importorskip('dm_control')

from embodied.envs import loconav


def first_obs(**kw):
  env = loconav.LocoNav('ant_maze_m', **kw)
  obs = env.step({'action': np.zeros(8, np.float32), 'reset': True})
  return env, obs


def test_default_keeps_both_copies_and_they_are_identical():
  env, obs = first_obs()
  assert 'walker_egocentric_camera' in env.obs_space
  np.testing.assert_array_equal(obs['image'], obs['walker_egocentric_camera'])


def test_ego_obs_false_drops_the_duplicate_only():
  env, obs = first_obs(ego_obs=False)
  assert 'walker_egocentric_camera' not in env.obs_space
  assert 'walker_egocentric_camera' not in obs
  assert obs['image'].shape == (64, 64, 3) and obs['image'].std() > 0
  # obs and space agree (ignoring dm_control's empty force/torque sensors,
  # which the space already omits), proprio kept.
  nonempty = {k for k, v in obs.items() if np.asarray(v).size}
  assert nonempty == set(env.obs_space)
  assert 'walker_joints_pos' in obs
