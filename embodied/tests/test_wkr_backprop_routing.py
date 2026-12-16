"""Fix 4 (block `fix_wkr_backprop`): the routing trick in
``Agent._wkr_backprop_loss``. Re-running a computation inside ``nj.pure`` on a
state copy where every entry but the policy's is stop-gradiented must (a) give
the policy exactly the pathwise gradient it would get with the other modules
held fixed and (b) give every other module zero gradient -- while one
``nj.grad`` still spans all modules, as in ``MultiOptimizer``."""
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import pytest

import embodied.jax.nets as nn

sg = jax.lax.stop_gradient


@pytest.fixture(autouse=True)
def cpu_only():
  jax.config.update('jax_platforms', 'cpu')
  old = nn.COMPUTE_DTYPE
  nn.COMPUTE_DTYPE = jnp.float32   # exact gradient comparisons
  yield
  nn.COMPUTE_DTYPE = old


class Model(nj.Module):

  def __init__(self):
    self.pol = nn.Linear(3, name='pol')
    self.dyn = nn.Linear(4, name='dyn')
    self.val = nn.Linear(1, name='val')

  def rollout(self, x):
    # state -> action -> next state -> value, twice (a 2-step imagination).
    for _ in range(2):
      a = jnp.tanh(self.pol(x))
      x = jnp.tanh(self.dyn(jnp.concatenate([x, a], -1)))
    return self.val(x).sum()

  def routed(self, x):
    prefix = self.pol.path + '/'
    state = {k: (v if k.startswith(prefix) else sg(v))
             for k, v in nj.context().items()}
    _, out = nj.pure(self.rollout, nested=True)(
        state, x, seed=nj.seed(), create=False, modify=True, ignore=True)
    return out


def run(method):
  x = jnp.asarray(np.random.RandomState(0).randn(5, 4), jnp.float32)

  def init():
    m = Model(name='m')
    return m.rollout(x)

  params, _ = nj.pure(init)({}, seed=0, create=True)

  def fn():
    m = Model(name='m')
    mods = [m.pol, m.dyn, m.val]
    loss, _, grads = nj.grad(lambda: getattr(m, method)(x), mods)()
    return loss, grads

  _, (loss, grads) = nj.pure(fn)(params, seed=1)
  return loss, grads


def split(grads, name):
  return {k: v for k, v in grads.items() if f'/{name}/' in k}


def test_routed_gradient_reaches_only_the_policy():
  _, grads = run('routed')
  for name in ('dyn', 'val'):
    for k, v in split(grads, name).items():
      np.testing.assert_array_equal(np.asarray(v), 0.0, err_msg=k)
  assert any(np.abs(np.asarray(v)).sum() > 0
             for v in split(grads, 'pol').values())


def test_policy_gradient_equals_plain_pathwise_gradient():
  loss_r, g_r = run('routed')
  loss_p, g_p = run('rollout')
  np.testing.assert_allclose(float(loss_r), float(loss_p), rtol=1e-6)
  for k, v in split(g_p, 'pol').items():
    np.testing.assert_allclose(np.asarray(g_r[k]), np.asarray(v), rtol=1e-5,
                               atol=1e-7, err_msg=k)
  # And the plain version DOES touch the other modules -- the leak the
  # routing exists to stop.
  assert any(np.abs(np.asarray(v)).sum() > 0
             for v in split(g_p, 'dyn').values())
