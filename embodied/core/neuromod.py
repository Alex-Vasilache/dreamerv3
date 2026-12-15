"""Act-time neuromodulators (AFFECT_PLAN.md Stage 1).

The acting agent carries a few slow internal signals that change how it acts
right now, step by step, with no gradient step in between (Doya 2002):

  DA   delta_t = r_t + gamma V_t - V_{t-1}       (TD error; reported)
  NA   temperature of the action noise            (mod_temp)
  ACh  trust in the current observation over the
       world model's own prediction                (mod_ach)

The controller runs beside the policy in the driver. Each step it reads the
policy's own value V_t and the world model's surprise S_t = KL(post || prior)
(agent outputs log/nm_value, log/nm_surprise), updates its state, and writes
the modulator values for the NEXT step into that step's observation
(`mod_temp`, `mod_ach`; spaces added by `NeuromodObs`). The agent applies them
inside its policy: the action is mean + temp * (sample - mean), and the RSSM
posterior is pulled toward the prior with logit = prior + ach * (post -
prior). Because they are observation keys they are stored in replay, so the
imagined agent can be given the same values at its starts.

Rules (`rule`):

  fixed  temp = temp0, ach = ach0 (the controls; temp0 tuned per world).
  na     tonic NA as in Aston-Jones & Cohen (2005): explore more when the
         world surprises more than usual and when value is falling.
         log temp = log temp0 + na_surprise * z(S) - na_trend * z(dV)
  ach    ACh as in Yu & Dayan (2005): unexpected change (surprise above its
         running level) raises trust in the senses over the prediction.
         ach = ach0 * exp(ach_surprise * z(S)), clipped to [ach_min, ach_max]
  both   na and ach together.

z(.) is a z-score against a slow running mean and variance (tau_slow_s), S
and V are first smoothed with tau_fast_s, dV = fast V - slow V.
"""

import elements
import embodied
import numpy as np


class NeuromodObs(embodied.Wrapper):
  """Adds the modulator observation keys with neutral values."""

  KEYS = ('mod_temp', 'mod_ach', 'mod_gamma', 'mod_vigour')

  def __init__(self, env, temp0=1.0, ach0=1.0):
    super().__init__(env)
    self._defaults = dict(mod_temp=temp0, mod_ach=ach0, mod_gamma=1.0,
                          mod_vigour=1.0)

  @property
  def obs_space(self):
    spaces = dict(self.env.obs_space)
    for k in self.KEYS:
      spaces[k] = elements.Space(np.float32)
    return spaces

  def step(self, action):
    obs = self.env.step(action)
    return {**obs, **{k: np.float32(v) for k, v in self._defaults.items()}}


class _Z:
  """Per-env running z-score: fast-smoothed input against slow statistics
  that persist across lives (the agent's sense of what is normal)."""

  def __init__(self, n, af, as_):
    self.af, self.as_ = af, as_
    self.x = np.zeros(n)
    self.mean = np.zeros(n)
    self.var = np.ones(n)
    self.k = np.zeros(n)

  def __call__(self, v, first):
    v = np.asarray(v, np.float64)
    self.x = np.where(first | (self.k == 0), v, self.x + self.af * (v - self.x))
    self.k += 1
    a = np.maximum(self.as_, 1.0 / self.k)
    d = self.x - self.mean
    self.mean += a * d
    self.var += a * (d * d - self.var)
    return np.clip(d / np.sqrt(self.var + 1e-8), -4, 4)


def _sig(x):
  return 1.0 / (1.0 + np.exp(-x))


class Neuromod:
  """Rules: fixed (controls), na, ach, both (the first pilot rules on world-
  model surprise), and baseline: the hand-coded literature mapping
  (AFFECT_PLAN.md step 3; Doya 2002), each signal setting one RL parameter:
    NA   unexpected uncertainty z(S - H[prior]) and falling value
         -> action temperature (beta): temp = temp0 exp(na_s zU - na_v zdV)
    ACh  expected uncertainty z(H[prior]) -> trust in the observation over
         the prediction (alpha): ach = ach_min + (1 - ach_min) sigma(ach_s zE)
    5-HT safety -(z(threat) + z(pain)) / sqrt 2 -> horizon scale (gamma):
         gamma_scale in [g_lo, g_hi], applied to imagined returns
    DA   value trend z(dV) -> vigour: drive gain 1 + vig_s (2 sigma - 1)
  Values reach the agent as observation keys mod_* (written for the next
  step), so they are also stored in replay for matched imagination."""

  def __init__(self, rule='fixed', temp0=1.0, ach0=1.0, dt=0.08,
               horizon=100, tau_fast_s=1.0, tau_slow_s=60.0,
               na_surprise=0.0, na_trend=0.0, ach_surprise=0.0,
               temp_min=0.25, temp_max=4.0, ach_min=0.5, ach_max=1.0,
               warmup_s=5.0, imag=False, g_lo=0.5, g_hi=1.5, ht_s=1.0,
               vig_s=0.0, **unused):
    del imag, unused
    assert rule in ('fixed', 'na', 'ach', 'both', 'baseline', 'random'), rule
    self.rule = rule
    self.temp0, self.ach0 = float(temp0), float(ach0)
    self.gamma = 1.0 - 1.0 / float(horizon)
    self.af = min(1.0, dt / tau_fast_s)
    self.as_ = min(1.0, dt / tau_slow_s)
    self.na_s, self.na_v = float(na_surprise), float(na_trend)
    self.ach_s = float(ach_surprise)
    self.tmin, self.tmax = float(temp_min), float(temp_max)
    self.amin, self.amax = float(ach_min), float(ach_max)
    self.g_lo, self.g_hi, self.ht_s = float(g_lo), float(g_hi), float(ht_s)
    self.vig_s = float(vig_s)
    self.warm = int(round(warmup_s / dt))
    self.state = None

  def _init(self, n):
    full = lambda v: np.full(n, v, np.float64)
    zs = lambda: _Z(n, self.af, self.as_)
    self.state = dict(
        v_prev=full(0.0), v_slow=full(0.0), t=full(0.0),
        temp=full(self.temp0), ach=full(self.ach0), gamma=full(1.0),
        vigour=full(1.0), z_s=zs(), z_u=zs(), z_e=zs(), z_t=zs(), z_p=zs(),
        z_d=_Z(n, 1.0, self.as_),
        # rule 'random': one Ornstein-Uhlenbeck process per input z (unit
        # stationary variance, time constant tau_fast), uninformative about
        # the agent's state.
        ou=np.zeros((5, n)), rng=np.random.RandomState(12345))

  def inject(self, obs):
    """Write the current modulator values into this step's observation."""
    n = len(obs['is_first'])
    if self.state is None:
      self._init(n)
    st = self.state
    first = obs['is_first']
    for k, v in (('temp', self.temp0), ('ach', self.ach0), ('gamma', 1.0),
                 ('vigour', 1.0)):
      st[k][first] = v
      obs['mod_' + k] = st[k].astype(np.float32)

  def update(self, obs, outs):
    """Read the agent's quantities and set the next step's values."""
    st = self.state
    first = np.asarray(obs['is_first'], bool)
    n = len(first)
    get = lambda k: np.asarray(outs.get(k, np.zeros(n)), np.float64).reshape(n)
    v, s = get('log/nm_value'), get('log/nm_surprise')
    he, threat = get('log/nm_prior_ent'), get('log/nm_threat')
    pain = np.asarray(obs.get('cost', np.zeros(n)), np.float64)
    r = np.asarray(obs['reward'], np.float64)
    delta = r + self.gamma * v - st['v_prev']
    delta[first] = 0.0
    st['v_prev'] = v.copy()
    st['v_slow'] = np.where(first, v, st['v_slow'] + self.as_ * (v - st['v_slow']))
    st['t'][first] = 0.0
    st['t'] += 1
    zs = st['z_s'](s, first)                 # raw surprise (pilot rules)
    zu = st['z_u'](s - he, first)            # unexpected uncertainty (NA)
    ze = st['z_e'](he, first)                # expected uncertainty (ACh)
    zt, zp = st['z_t'](threat, first), st['z_p'](pain, first)
    zd = st['z_d'](v - st['v_slow'], first)  # value trend (DA)
    warm = st['t'] > self.warm
    temp = np.full(n, self.temp0)
    ach = np.full(n, self.ach0)
    gam = np.ones(n)
    vig = np.ones(n)
    if self.rule in ('na', 'both'):
      temp = np.clip(self.temp0 * np.exp(self.na_s * zs - self.na_v * zd),
                     self.tmin, self.tmax)
    if self.rule in ('ach', 'both'):
      ach = np.clip(self.ach0 * np.exp(self.ach_s * zs), self.amin, self.amax)
    if self.rule == 'random':
      # Control for step 4: the baseline's formulas and ranges, driven by
      # random z-like signals instead of the RL quantities -- the same amount
      # of modulation, carrying no information.
      ou, rng = st['ou'], st['rng']
      ou[:, first] = rng.randn(5, int(np.sum(first)))
      ou += self.af * (-ou) + np.sqrt(2 * self.af) * rng.randn(*ou.shape)
      zu, zd, ze, zt, zp = ou
    if self.rule in ('baseline', 'random'):
      temp = np.clip(self.temp0 * np.exp(self.na_s * zu - self.na_v * zd),
                     self.tmin, self.tmax)
      ach = self.amin + (self.amax - self.amin) * _sig(self.ach_s * ze)
      safety = _sig(-self.ht_s * (zt + zp) / np.sqrt(2))
      gam = self.g_lo + (self.g_hi - self.g_lo) * safety
      vig = 1.0 + self.vig_s * (2 * _sig(zd) - 1)
    for k, val, neutral in (('temp', temp, self.temp0), ('ach', ach, self.ach0),
                            ('gamma', gam, 1.0), ('vigour', vig, 1.0)):
      st[k] = np.where(warm, val, neutral)
    f = np.float32
    return {
        'log/nm_delta': delta.astype(f), 'log/nm_temp': st['temp'].astype(f),
        'log/nm_ach': st['ach'].astype(f), 'log/nm_gamma': st['gamma'].astype(f),
        'log/nm_vigour': st['vigour'].astype(f),
        'log/nm_zunexpected': zu.astype(f), 'log/nm_zexpected': ze.astype(f),
        'log/nm_ztrend': zd.astype(f)}

  def wrap(self, policy):
    def fn(carry, obs, **kw):
      self.inject(obs)
      carry, acts, outs = policy(carry, obs, **kw)
      outs = {**outs, **self.update(obs, outs)}
      return carry, acts, outs
    return fn
