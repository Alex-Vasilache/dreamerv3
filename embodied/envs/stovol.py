"""Stochasticity x volatility prediction task (Piray & Daw 2024, Nat Commun 15:9073).

A hidden position (the "bird") follows a Gaussian random walk with variance
`vol`; each trial shows an outcome (the "bag") = bird + Gaussian noise with
variance `sto`. On every step the agent's action is its prediction of the next
outcome; the outcome is then revealed and the reward is the negative squared
prediction error. One episode is one block of `length` trials with (vol, sto)
drawn from the 2 x 2 design and never announced.

  fixed: '' trains on the generator. A path to an .npz with `bag` (T, K) replays
         those K sequences in order, one per episode (used to play the
         participants' exact blocks at evaluation).
  log:   write one CSV row per trial to <logdir>/stovol_trials.csv
         (episode, trial, vol, sto, bag, pred) for the model-agnostic analysis.

AFFECT_PLAN.md, Study 1A.
"""
import elements
import embodied
import numpy as np


class StoVol(embodied.Env):

  def __init__(
      self, task='piray', length=50, vols=(4.0, 49.0), stos=(16.0, 64.0),
      center=55.0, spread=10.0, scale=30.0, span=50.0, fixed='', log=False,
      seed=None, logdir=None):
    del task
    self.length = int(length)
    self.vols = np.asarray(vols, np.float64)
    self.stos = np.asarray(stos, np.float64)
    self.center, self.spread = float(center), float(spread)
    self.scale, self.span = float(scale), float(span)
    self.rng = np.random.default_rng(seed)
    self.fixed = None
    if fixed:
      d = np.load(fixed)
      self.fixed = dict(bag=np.asarray(d['bag'], np.float64),
                        vol=np.asarray(d['vol'], np.float64),
                        sto=np.asarray(d['sto'], np.float64))
      self.length = self.fixed['bag'].shape[0]
    self.log = None
    if log and logdir is not None:
      path = elements.Path(logdir)
      path.mkdir()
      fname = path / 'stovol_trials.csv'
      new = not fname.exists()
      self.log = open(str(fname), 'a')
      if new:
        self.log.write('episode,trial,vol,sto,bag,pred\n')
    self.episode = -1
    self.t = 0
    self.done = True
    self.bags = None

  @property
  def obs_space(self):
    return {
        'outcome': elements.Space(np.float32, (1,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
        'log/vol': elements.Space(np.float32),
        'log/sto': elements.Space(np.float32),
        'log/abs_err': elements.Space(np.float32),
    }

  @property
  def act_space(self):
    return {
        'reset': elements.Space(bool),
        'action': elements.Space(np.float32, (1,), -1.0, 1.0),
    }

  def _new_block(self):
    self.episode += 1
    if self.fixed is not None:
      k = self.episode % self.fixed['bag'].shape[1]
      self.vol, self.sto = self.fixed['vol'][k], self.fixed['sto'][k]
      self.bags = self.fixed['bag'][:, k]
      return
    self.vol = self.rng.choice(self.vols)
    self.sto = self.rng.choice(self.stos)
    steps = np.r_[0.0, np.sqrt(self.vol) * self.rng.standard_normal(self.length - 1)]
    bird = self.center + self.spread * self.rng.standard_normal() + np.cumsum(steps)
    self.bags = bird + np.sqrt(self.sto) * self.rng.standard_normal(self.length)

  def step(self, action):
    if action.pop('reset') or self.done:
      self._new_block()
      self.t = 0
      self.done = False
      return self._obs(0.0, 0.0, 0.0, is_first=True)
    pred = self.center + self.span * float(np.clip(action['action'][0], -1, 1))
    bag = float(self.bags[self.t])
    err = bag - pred
    if self.log is not None:
      self.log.write(f'{self.episode},{self.t},{self.vol:g},{self.sto:g},{bag:.4f},{pred:.4f}\n')
      self.log.flush()
    self.t += 1
    self.done = self.t >= self.length
    reward = -(err / self.scale) ** 2
    return self._obs((bag - self.center) / self.scale, reward, abs(err),
                     is_last=self.done)

  def _obs(self, outcome, reward, abs_err, is_first=False, is_last=False):
    return dict(
        outcome=np.array([outcome], np.float32),
        reward=np.float32(reward),
        is_first=is_first,
        is_last=is_last,
        is_terminal=False,
        **{'log/vol': np.float32(self.vol), 'log/sto': np.float32(self.sto),
           'log/abs_err': np.float32(abs_err)})

  def close(self):
    if self.log is not None:
      self.log.close()
