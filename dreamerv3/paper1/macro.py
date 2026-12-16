"""Macro-action codec for paper 1 (artifact eqs. 1-4), numpy only.

A macro A = (k, C) describes Delta steps of actions a_0..a_{Delta-1}:
  k  length bin (eq. 3): exact for Delta <= M, then about Delta/M wide.
  C  [M, d] DCT-II coefficients on the clock u_j = (j + 1/2) / Delta (eq. 1).
Discrete actions are one-hot (d = number of actions), continuous ones are the
raw action vector (d = action dims, assumed in [-1, 1]).

decode() rebuilds per-step scores with DCT-III (eq. 2) on any length;
sample() draws a length from the bin and one action per step (eq. 4).
"""

import numpy as np


def bin_edges(M, max_len=128):
  """Edges e_0 = 1 < e_1 < ...; bin k = [e_k, e_{k+1} - 1] (eq. 3)."""
  e = [1]
  while e[-1] <= max_len:
    x = e[-1]
    e.append(x + (1 if x <= M else int(np.ceil(x / M))))
  return np.array(e)


def bin_of(length, M, max_len=128):
  """(k, lo, hi) of the bin holding `length`."""
  e = bin_edges(M, max(max_len, length))
  k = int(np.searchsorted(e, length, side='right') - 1)
  return k, int(e[k]), int(e[k + 1] - 1)


def _basis(length, M):
  j = np.arange(length)
  m = np.arange(M)
  u = (j + 0.5) / length
  B = np.cos(np.pi * m[None, :] * u[:, None])  # [length, M]
  B[:, m >= length] = 0.0
  return B


def encode(actions, M):
  """actions [Delta, d] float -> C [M, d] (eq. 1)."""
  a = np.asarray(actions, np.float64)
  D = a.shape[0]
  w = np.where(np.arange(M) == 0, 1.0, 2.0)
  return (w[:, None] / D) * (_basis(D, M).T @ a)


def decode(C, length):
  """C [M, d] -> scores [length, d] (eq. 2)."""
  return _basis(length, C.shape[0]) @ C


def one_hot(idx, n):
  out = np.zeros((len(idx), n))
  out[np.arange(len(idx)), np.asarray(idx, int)] = 1.0
  return out


def sample(C, length, rng, discrete, kappa=10.0, noise=0.0, M=None,
           sample_length=True, coherent=False):
  """Draw a concrete action sequence from macro (bin of `length`, C).

  discrete: returns int indices [Delta'], sampled from softmax(kappa * score).
    coherent=True uses one uniform draw for every step (inverse CDF with a
    shared random number), so neighbouring steps agree instead of flickering.
  continuous: returns [Delta', d] = clip(score + noise * N(0, 1), -1, 1).
  """
  M = M or C.shape[0]
  if sample_length:
    _, lo, hi = bin_of(length, M)
    L = int(rng.integers(lo, hi + 1))
  else:
    L = length
  s = decode(C, L)
  if discrete:
    z = kappa * s
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    cum = p.cumsum(-1)
    r = np.full((L, 1), rng.random()) if coherent else rng.random((L, 1))
    return (r > cum).sum(-1).clip(0, C.shape[1] - 1)
  return np.clip(s + noise * rng.standard_normal(s.shape), -1, 1)
