"""How the robot feels: a readout from RL quantities to the face (no steering).

The chosen path (roadmap page; Alex, 2026-11-26): RL quantities ->
neuromodulator levels -> P, A, D -> face, first as a readout only.

Definitions (Alex, 2026-11-30; backing in docs/robot/AFFECT_PLAN.md):
  dopamine  DA = sigma(z(m)), m = TD error delta_t = r_t + gamma V_t - V_{t-1}
            faded over `mood_s` (2 s), fixed scale
            `da_scale` (12-07, 0.005; halved to 0.0025 on 12-08 because DA barely moved once
            TD errors shrank; was 0.5 s and a 60 s z-score)
  arousal   NA = sigma(z(CE - H[prior])), unexpected uncertainty = the world
            model's surprise beyond expected (Yu & Dayan 2005; default since
            11-30). CE = KL(post || prior) + H[post], the cross-entropy of the
            outcome under the prediction, whose expectation is H[prior]
            (12-09; was KL - H[prior], which read 'calm' whenever the model
            stayed unsure after an observation). Old recordings without
            H[post] fall back to KL - H[prior]. arousal='pearce_hall': a_t = eta |delta_t| + (1 - eta)
            a_{t-1}, eta 0.07; NA = sigma(z(a)) (the 11-16 robot default)
  serotonin 5HT = sigma(z(V faded over `value_s`, 60 s)), the value level
  acetylcholine (not on the face): ACh = sigma(z(H[prior]))
  P, A, D = clip(MIX @ (2 [DA, NA, 5HT, ACh] - 1)), see MIX below;
  z over `slow_s` (60 s).
Default scaling since 12-09 (Alex): divisive normalisation at half gain,
  level = sigma((x - slow mean) / (sigma0 + slow RMS)) for all four inputs
  (Divisive, SIGMA0); the sigma(z) / fixed da_scale forms above are norm='z'.
Also reported: the world model's surprise beyond expected, S - H[prior]
(the noradrenaline signal the baseline steering uses).
"""

import math

import numpy as np



def sigmoid(x):
  return 1.0 / (1.0 + math.exp(-x))


class Running:
  """Fast-smoothed input, z-scored against slow running statistics."""

  def __init__(self, af, as_):
    self.af, self.as_ = af, as_
    self.x = None
    self.mean, self.var = 0.0, 1.0
    self.n = 0

  def __call__(self, v):
    v = float(v)
    self.x = v if self.x is None else self.x + self.af * (v - self.x)
    self.n += 1
    a = max(self.as_, 1.0 / self.n)   # quick start, then slow
    d = self.x - self.mean
    self.mean += a * d
    self.var += a * (d * d - self.var)
    return float(np.clip((self.x - self.mean) / math.sqrt(self.var + 1e-8),
                         -4, 4))


class Divisive:
  """Divisive normalisation (Carandini & Heeger 2012): the input's deviation
  from its slow baseline, divided by a fixed noise floor sigma0 plus the slow
  RMS of recent deviations, through tanh (firing-rate saturation). Busy
  signals are scaled down to a common range; quiet ones (deviations below
  sigma0) stay near 0 instead of being blown up as a z-score would."""

  def __init__(self, as_, sigma0, gain=0.5):
    self.as_, self.s0, self.gain = as_, float(sigma0), float(gain)
    self.mean, self.var, self.n = None, 0.0, 0

  def __call__(self, v):
    v = float(v); self.n += 1
    if self.mean is None: self.mean = v
    a = max(self.as_, 1.0 / self.n)
    d = v - self.mean
    self.mean += a * d
    self.var += a * (d * d - self.var)
    # Same gain as the z-score path, sigma(z) = (1 + tanh(z / 2)) / 2 (12-09):
    # tanh at full gain saturated (5-HT pinned near +1).
    return math.tanh(self.gain * d / (self.s0 + math.sqrt(self.var)))


# Noise floors for norm='divisive' (12-09): each input's median 2 s standard
# deviation over the saved e45280/e45287 clips (divnorm/raw.py), i.e. the
# wiggle too small to call an event. Inputs: faded TD error, smoothed
# surprise beyond expected, 60 s value, smoothed prior entropy.
SIGMA0 = dict(dopamine=8e-4, noradrenaline=1.2, serotonin=3e-3,
              acetylcholine=0.17)


# Neuromodulators -> P, A, D (rows), columns DA, NA, 5-HT, ACh (centred).
#   P = DA - 0.3 NA   (DA: Drevets 2001, Rutledge 2015; -NA: yohimbine anxiety,
#                      Charney et al.)
#   A = NA + 0.3 ACh  (NA: LC/pupil, Joshi 2016; ACh: slow pupil dilations
#                      follow cholinergic activity, Reimer et al. 2016)
#   D = 5-HT          (Raleigh 1991, Moskowitz 2001)
MIX = ((1.0, -0.3, 0.0, 0.0),
       (0.0, 1.0, 0.0, 0.3),
       (0.0, 0.0, 1.0, 0.0))


class Feelings:

  def __init__(self, hz=65.0, horizon=260, mood_s=2.0, slow_s=60.0,
               eta=0.07, arousal='surprise', value_s=60.0, mix=None,
               na_s=0.3, ht_norm_s=60.0, da_scale=0.0025, ach_s=1.0,
               norm='divisive', sigma0=None, div_gain=0.5):
    self.gamma = 1.0 - 1.0 / horizon
    self.fade = math.exp(-1.0 / (mood_s * hz))
    self.eta = eta
    # DA scale (Alex 12-07: DA fluctuated far too much). The per-step critic
    # jitter (std dV ~0.04) is ~4x the charging reward (~0.01/step), and a
    # 60 s z-score blew that noise up to the full range. Now: TD error faded
    # over 2 s and divided by a fixed scale (reward units per step), so DA
    # moves only on real good/bad news. da_scale=0 restores the z-score.
    self.da_scale = float(da_scale)
    self.arousal_mode = arousal
    self.mix = np.array(MIX if mix is None else mix, np.float64)
    # Serotonin's input: the value level smoothed over value_s (Alex 11-30;
    # Cohen, Amoroso & Uchida 2015: tonic DRN firing tracks context value
    # over minutes; Daw, Kakade & Dayan 2002: tonic 5-HT = average reward).
    self.vfade = math.exp(-1.0 / (value_s * hz))
    self.vslow = None
    # NA input smoothed over na_s (Alex 12-01): per-step surprise is noisy.
    self.nfade = math.exp(-1.0 / (na_s * hz))
    self.unexp = None
    # ACh input smoothed over ach_s (Alex 12-07: ACh flickered). The prior
    # entropy's per-step noise (std ~2.4 nats) is ~5x its slow variation and
    # was z-scored raw; a 1 s fade cuts the jitter ~50x. 0 = no fade.
    self.afade = math.exp(-1.0 / (ach_s * hz)) if ach_s else 0.0
    self.ent = None
    as_ = min(1.0, 1.0 / (slow_s * hz))
    self.z = {k: Running(1.0, as_) for k in (
        'mood', 'arousal', 'threat', 'pain', 'expected', 'unexpected')}
    # Serotonin's norm window (ht_norm_s). 60 s tested best offline (12-01);
    # early in training V keeps falling as the critic learns the robot
    # starves, which holds z(V) < 0 (D ~ -0.7 at 0.2 M) until V settles.
    self.z['vslow'] = Running(1.0, min(1.0, 1.0 / (ht_norm_s * hz)))
    # norm='divisive' (default since 12-09, Alex): one rule for all four
    # modulators, at half gain, instead of the fixed DA scale and the 60 s
    # z-scores (see Divisive). norm='z' restores the old readout.
    self.norm = norm
    s0 = dict(SIGMA0, **(sigma0 or {}))
    self.div = {k: Divisive(as_, s0[k], div_gain) for k in s0}
    self.v_prev = None
    self.mood = 0.0
    self.ph = 0.0

  def step(self, reward, value, surprise, prior_ent, threat=0.0, pain=0.0,
           first=False, post_ent=0.0):
    if first or self.v_prev is None:
      delta = pleasure = 0.0
      self.mood = 0.0
    else:
      delta = reward + self.gamma * value - self.v_prev
      pleasure = reward + self.gamma * (value - self.v_prev)
    self.v_prev = value
    # Dopamine (Alex 11-30): the TD error alone, faded over mood_s (Schultz,
    # Dayan & Montague 1997; Rutledge et al. 2014's prediction-error term).
    # The value level goes to serotonin, so DA = fast, 5-HT = slow.
    self.mood = self.fade * self.mood + (1 - self.fade) * delta
    self.ph = self.eta * abs(delta) + (1 - self.eta) * self.ph
    z = self.z
    da = (sigmoid(self.mood / self.da_scale) if self.da_scale
          else sigmoid(z['mood'](self.mood)))
    u = surprise + post_ent - prior_ent   # CE - H[prior] (12-09)
    self.unexp = u if (first or self.unexp is None) else (
        self.nfade * self.unexp + (1 - self.nfade) * u)
    unexpected = z['unexpected'](self.unexp)
    # Arousal (Alex 11-30): NA = unexpected uncertainty, the world model's
    # surprise beyond what it expected (Yu & Dayan 2005); 'pearce_hall'
    # keeps the 11-16 robot default (running |TD error|).
    na = sigmoid(unexpected if self.arousal_mode == 'surprise'
                 else z['arousal'](self.ph))
    self.vslow = value if self.vslow is None else (
        self.vfade * self.vslow + (1 - self.vfade) * value)
    ht = sigmoid(z['vslow'](self.vslow))
    self.ent = prior_ent if (first or self.ent is None) else (
        self.afade * self.ent + (1 - self.afade) * prior_ent)
    ach = sigmoid(z['expected'](self.ent))
    if self.norm == 'divisive':
      dv = self.div
      da = 0.5 + 0.5 * dv['dopamine'](self.mood)
      na = 0.5 + 0.5 * dv['noradrenaline'](self.unexp)
      ht = 0.5 + 0.5 * dv['serotonin'](self.vslow)
      ach = 0.5 + 0.5 * dv['acetylcholine'](self.ent)
    # NM -> PAD (Alex 12-01): centred levels c = 2 x - 1 through MIX
    # (rows P, A, D; columns DA, NA, 5-HT, ACh); backing in AFFECT_PLAN.md.
    c = 2 * np.array([da, na, ht, ach]) - 1
    p, a, d = (float(x) for x in np.clip(self.mix @ c, -1, 1))
    return dict(delta=delta, pleasure=pleasure, mood=self.mood,
                dopamine=da, noradrenaline=na, serotonin=ht,
                acetylcholine=ach, unexpected=unexpected, P=p, A=a, D=d,
                face_v=p, face_a=float(np.clip(0.45 + 0.5 * a, 0, 1)),
                # Face driven by the P/A/D axes only (Alex 12-02): no direct
                # pain grimace; pain acts through the reward and so through DA.
                face_d=d, face_p=0.0)


def series(rec, robots, hz=65.0, horizon=None, **kw):
  """Feelings over a recorded rollout (tools/arena_rollout.py arrays).
  FEELINGS_NORM=z in the environment re-renders with the old z-score readout."""
  import os
  if os.environ.get('FEELINGS_NORM'):
    kw.setdefault('norm', os.environ['FEELINGS_NORM'])
  # Same gamma as the agent (12-09): the live readout gets agent.horizon
  # (333 in the arena runs) but offline replays used 260, which biased the
  # TD error by (1/260 - 1/333) V. Recordings now store it.
  if horizon is None:
    horizon = int(rec['horizon']) if 'horizon' in rec else 333
  out = []
  for k in range(robots):
    f = Feelings(hz, horizon, **kw)
    rows = []
    for t in range(len(rec['reward'])):
      rows.append(f.step(
          rec['reward'][t][k], rec['nm_value'][t][k], rec['nm_surprise'][t][k],
          rec['nm_prior_ent'][t][k], rec['nm_threat'][t][k],
          rec['pain'][t][k], bool(rec['first'][t][k]),
          post_ent=float(rec['nm_post_ent'][t][k]) if 'nm_post_ent' in rec
          else 0.0))
    out.append(rows)
  return out


class FaceHook:
  """Live feelings for every driver env, shown on the robots' phone screens.

  Wraps the training policy (embodied/run/train.py, run.faces): after each
  policy step it updates one Feelings per env from the agent's log/nm_*
  outputs (needs agent.neuromod.enable) and the observation, sends
  (P, A, D, pain) to the arena (embodied.envs.arena.set_faces), and logs
  log/feel_P, log/feel_A, log/feel_D."""

  def __init__(self, hz=65.0, horizon=260):
    self.hz, self.horizon = hz, horizon
    self.feel = None

  def wrap(self, policy):
    from embodied.envs import arena

    def fn(carry, obs, **kw):
      carry, acts, outs = policy(carry, obs, **kw)
      n = len(obs['is_first'])
      if self.feel is None:
        self.feel = [Feelings(self.hz, self.horizon) for _ in range(n)]
      faces, P, A, D = [], [], [], []
      pain = obs.get('cost', np.zeros(n))
      for i in range(n):
        r = self.feel[i].step(
            float(obs['reward'][i]), float(outs['log/nm_value'][i]),
            float(outs['log/nm_surprise'][i]),
            float(outs['log/nm_prior_ent'][i]),
            float(outs['log/nm_threat'][i]), float(pain[i]),
            bool(obs['is_first'][i]),
            post_ent=float(outs.get('log/nm_post_ent', np.zeros(n))[i]))
        faces.append((r['face_v'], r['face_a'], r['face_d'], r['face_p']))
        P.append(r['P']); A.append(r['A']); D.append(r['D'])
      arena.set_faces(faces)
      outs = dict(outs, **{'log/feel_P': np.float32(P),
                           'log/feel_A': np.float32(A),
                           'log/feel_D': np.float32(D)})
      return carry, acts, outs
    return fn
