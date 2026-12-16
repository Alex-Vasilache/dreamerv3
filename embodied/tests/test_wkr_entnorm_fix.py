"""Fix 1 of the 2026-12-16 ant maze bug hunt (config block `fix_wkr_entnorm`).

`bounded_normal` (embodied/jax/heads.py) gives PER-ELEMENT minent/maxent, but
the worker entropy controller divided them by the action dim L as if they
were Director's totals (TF nets.py:392 + agent.py:362). On the 8-dim ant the
normalized entropy then read ~0.9 where the true per-dim value was ~0.45.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from embodied.jax import outs
from dreamerv3.hrl.losses import worker_entropy_range


@pytest.fixture(autouse=True)
def cpu_only():
  jax.config.update('jax_platforms', 'cpu')
  yield


def normal_head(std, B=2, T=5, L=8, minstd=0.1, maxstd=1.0):
  """What bounded_normal returns: per-element entropy and range."""
  mean = jnp.zeros((B, T, L))
  out = outs.Normal(mean, std)
  out.minent = outs.Normal(jnp.zeros_like(mean), minstd).entropy()
  out.maxent = outs.Normal(jnp.zeros_like(mean), maxstd).entropy()
  return out


def norm(head, fix):
  ent = head.entropy()[:, :-1]
  lo, hi = worker_entropy_range(head, ent, fix)
  return np.asarray((ent - lo) / (hi - lo))


def test_fixed_matches_hand_computed_per_dim_value():
  # std 0.28 between minstd 0.1 and maxstd 1.0 (the h1401 operating point).
  head = normal_head(0.28)
  want = (np.log(0.28) - np.log(0.1)) / (np.log(1.0) - np.log(0.1))
  np.testing.assert_allclose(norm(head, True), want, rtol=1e-5)
  assert 0.4 < want < 0.5


def test_fixed_spans_zero_to_one_between_minstd_and_maxstd():
  np.testing.assert_allclose(norm(normal_head(0.1), True), 0.0, atol=1e-5)
  np.testing.assert_allclose(norm(normal_head(1.0), True), 1.0, atol=1e-5)


def test_old_behaviour_reads_far_above_target():
  """The bug, asserted: at std 0.28 the old value reads ~0.89 (h1401 logged
  0.909), above the 0.5 target, so the controller relaxed the bonus to its
  floor -- while the true per-dim value ~0.45 is BELOW target."""
  old = norm(normal_head(0.28), False)
  new = norm(normal_head(0.28), True)
  assert (old > 0.85).all() and (new < 0.5).all(), (old.mean(), new.mean())


def test_categorical_total_range_unchanged():
  """A categorical head's range is a TOTAL scalar: still divided by L."""
  B, T, L, C = 2, 5, 4, 8
  logits = jnp.zeros((B, T, L, C))
  ent = jnp.full((B, T - 1, L), np.log(C))   # uniform -> max per-dim entropy

  class Head:
    minent = 0.0
    maxent = float(L * np.log(C))

  for fix in (False, True):
    lo, hi = worker_entropy_range(Head, ent, fix)
    np.testing.assert_allclose(np.asarray((ent - lo) / (hi - lo)), 1.0,
                               rtol=1e-6)
