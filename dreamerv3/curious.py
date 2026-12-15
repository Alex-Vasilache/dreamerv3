"""Curiosity gated by satiety (AFFECT_PLAN.md Stage 2; Alex, 2026-11-25).

Spare-time pleasure for a homeostatic agent: once its needs are met, the
agent is rewarded for going where its world model can still learn.

* Curiosity (Plan2Explore, Sekar et al. 2020): an ensemble of `members`
  small networks predicts the next posterior state stoch_{t+1} from
  (feat_t, action_t), trained on replay. The intrinsic reward of a
  transition is their disagreement (mean variance across members), which is
  high where the model has not learnt yet and low on noise it has learnt is
  noise. It is normalised by its running mean, so `weight` is in units of
  "an average-curiosity step".
* Gate: a head `sat` predicts satiety from the latent state, trained on an
  observation entry (`gate_key`[`gate_index`], e.g. energy), and the
  intrinsic reward is scaled by clip(sat, 0, 1) ** `gate_power`. A starving
  agent gets no curiosity reward; a fed one does.

The imagined reward becomes rew + weight * gate * curiosity, with the
curiosity of transition t -> t+1 credited at t+1 as DreamerV3's reward head
is (reward on arrival).
"""

import jax
import jax.numpy as jnp
import ninjax as nj

import embodied.jax.nets as nn

f32 = jnp.float32
sg = jax.lax.stop_gradient


class Ensemble(nj.Module):

  members: int = 5
  layers: int = 2
  units: int = 256

  def __init__(self, out):
    self.out = int(out)

  def __call__(self, x):
    preds = []
    for i in range(self.members):
      h = self.sub(f'mlp{i}', nn.MLP, self.layers, self.units)(x)
      preds.append(self.sub(f'out{i}', nn.Linear, self.out)(h))
    return jnp.stack([f32(p) for p in preds], 0)   # (M, ..., out)


def target_of(feat):
  """The quantity predicted: the flattened posterior stoch sample."""
  stoch = feat['stoch']
  return f32(stoch.reshape((*stoch.shape[:2], -1)))


def ensemble_loss(ens, inp, act, target):
  """Mean squared error of every member on (inp_t, act_t) -> target_{t+1}.
  inp, act: (B, T, .) ; target: (B, T, D). Returns (B, T) with 0 at T-1."""
  x = jnp.concatenate([sg(inp[:, :-1]), sg(act[:, :-1])], -1)
  pred = ens(x)                                   # (M, B, T-1, D)
  err = ((pred - sg(target[:, 1:])[None]) ** 2).mean(-1).mean(0)
  return jnp.concatenate([err, jnp.zeros_like(err[:, :1])], 1)


def disagreement(ens, inp, act):
  """Intrinsic reward per imagined state, on arrival: (N, H+1), 0 at t=0."""
  x = jnp.concatenate([sg(inp[:, :-1]), sg(act[:, :-1])], -1)
  pred = ens(x)                                   # (M, N, H, D)
  dis = pred.var(0).mean(-1)                      # (N, H)
  return jnp.concatenate([jnp.zeros_like(dis[:, :1]), dis], 1)
