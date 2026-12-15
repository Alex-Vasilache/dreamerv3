"""ORIGINAL (11-26) feelings, kept only for the original-style voice in tools/voice_synth.py --style original (Alex 12-02 liked that voice).
How the robot feels: a readout from RL quantities to the face (no steering).

The chosen path (roadmap page; Alex, 2026-11-26): RL quantities ->
neuromodulator levels -> P, A, D -> face, first as a readout only.

P and A follow the definitions decided on 2026-11-16 (docs/robot/EMOTION.md,
"Decided definitions"); D uses serotonin/safety until empowerment is
available in the arena.
  pleasure  p_t = r_t + gamma (V_t - V_{t-1}), Rutledge's form with the agent's
            value; mood = exponentially faded p over `mood_s` (0.5 s)
            dopamine level DA = sigma(z(mood))
  arousal   Pearce-Hall with the current error: a_t = eta |delta_t| +
            (1 - eta) a_{t-1}, eta 0.07; NA = sigma(z(a))
  dominance serotonin, safety: 5HT = sigma(-(z(threat) + z(pain)) / sqrt 2)
  acetylcholine (not on the face): ACh = sigma(z(H[prior]))
  P = 2 DA - 1, A = 2 NA - 1, D = 2 5HT - 1; z over `slow_s` (60 s).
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


class Feelings:

  def __init__(self, hz=65.0, horizon=260, mood_s=0.5, slow_s=60.0,
               eta=0.07):
    self.gamma = 1.0 - 1.0 / horizon
    self.fade = math.exp(-1.0 / (mood_s * hz))
    self.eta = eta
    as_ = min(1.0, 1.0 / (slow_s * hz))
    self.z = {k: Running(1.0, as_) for k in (
        'mood', 'arousal', 'threat', 'pain', 'expected', 'unexpected')}
    self.v_prev = None
    self.mood = 0.0
    self.ph = 0.0

  def step(self, reward, value, surprise, prior_ent, threat=0.0, pain=0.0,
           first=False):
    if first or self.v_prev is None:
      delta = pleasure = 0.0
      self.mood = 0.0
    else:
      delta = reward + self.gamma * value - self.v_prev
      pleasure = reward + self.gamma * (value - self.v_prev)
    self.v_prev = value
    self.mood = self.fade * self.mood + (1 - self.fade) * pleasure
    self.ph = self.eta * abs(delta) + (1 - self.eta) * self.ph
    z = self.z
    da = sigmoid(z['mood'](self.mood))
    na = sigmoid(z['arousal'](self.ph))
    ht = sigmoid(-(z['threat'](threat) + z['pain'](pain)) / math.sqrt(2))
    ach = sigmoid(z['expected'](prior_ent))
    unexpected = z['unexpected'](surprise - prior_ent)
    p, a, d = 2 * da - 1, 2 * na - 1, 2 * ht - 1
    return dict(delta=delta, pleasure=pleasure, mood=self.mood,
                dopamine=da, noradrenaline=na, serotonin=ht,
                acetylcholine=ach, unexpected=unexpected, P=p, A=a, D=d,
                face_v=p, face_a=float(np.clip(0.45 + 0.5 * a, 0, 1)),
                face_d=d, face_p=float(np.clip(pain, 0, 1)))


def series(rec, robots, hz=65.0, horizon=260):
  """Feelings over a recorded rollout (tools/arena_rollout.py arrays)."""
  out = []
  for k in range(robots):
    f = Feelings(hz, horizon)
    rows = []
    for t in range(len(rec['reward'])):
      rows.append(f.step(
          rec['reward'][t][k], rec['nm_value'][t][k], rec['nm_surprise'][t][k],
          rec['nm_prior_ent'][t][k], rec['nm_threat'][t][k],
          rec['pain'][t][k], bool(rec['first'][t][k])))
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
            bool(obs['is_first'][i]))
        faces.append((r['face_v'], r['face_a'], r['face_d'], r['face_p']))
        P.append(r['P']); A.append(r['A']); D.append(r['D'])
      arena.set_faces(faces)
      outs = dict(outs, **{'log/feel_P': np.float32(P),
                           'log/feel_A': np.float32(A),
                           'log/feel_D': np.float32(D)})
      return carry, acts, outs
    return fn
