"""Variable-time macro-action ("jumpy") hierarchical agent.

Design: https://claude.ai/artifact/38UQ9QjB4xdbCcUP1w1J85 (2026-12-11).

  * World model: the unchanged DreamerV3 RSSM, trained with gradients on the
    last `jumpy.window` steps of each replay sequence.
  * No-gradient pass: every train step first filters the WHOLE sequence
    (batch_length >= window, >= 2 x the longest jump) without gradients. Its
    states are the carry for the gradient window, the replay write-back, and
    the targets for the jump model.
  * Macro action A = (len, code). len = log of the duration in base time units
    (seconds); code = the first M cosine (DCT-II) coefficients of the action
    sequence on a normalised clock u in (0, 1). Exact for durations <= M steps.
  * Jump model F: (s_t, A) -> s_{t+D} in one call, with reward / continuation
    read out from (s_t, A, predicted end state).
  * Manager: picks a goal code every `jumpy.wkr_jumps` jumps (Director goal
    autoencoder, 8x8 one-hot). Worker: picks macro actions toward the goal,
    paid after every jump by cosine_max(end state, goal). Imagination chains
    mgr_steps x wkr_jumps jumps; all discounts are gamma_s ** duration.

Everything time-related is in base units (one base unit = one step at rate 1),
so the same config means the same behaviour at every control rate; only
`jumpy.dt` (= 1 / rate) changes.
"""

import math
import re

import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax

from . import rssm

f32 = jnp.float32
i32 = jnp.int32
sg = jax.lax.stop_gradient
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
isimage = lambda s: s.dtype == np.uint8 and len(s.shape) == 3


def cosine_max(goal, feat):
  goal, feat = f32(goal), f32(feat)
  gnorm = jnp.linalg.norm(goal, axis=-1, keepdims=True) + 1e-12
  fnorm = jnp.linalg.norm(feat, axis=-1, keepdims=True) + 1e-12
  norm = jnp.maximum(gnorm, fnorm)
  return ((goal / norm) * (feat / norm)).sum(-1)


def lambda_return(rew, disc, val, lam):
  """ret_t = r_t + d_t ((1 - lam) v_{t+1} + lam ret_{t+1}); ret_T = v_T.

  rew, disc: [B, T]; val: [B, T + 1]. Returns [B, T].
  """
  rets = [val[:, -1]]
  for t in reversed(range(rew.shape[1])):
    nxt = (1 - lam) * val[:, t + 1] + lam * rets[-1]
    rets.append(rew[:, t] + disc[:, t] * nxt)
  return jnp.stack(list(reversed(rets))[:-1], 1)


class JumpyAgent(embodied.jax.Agent):

  banner = ['--- Jumpy macro-action agent ---']

  def __init__(self, obs_space, act_space, config):
    self.obs_space = obs_space
    self.act_space = act_space
    self.config = config
    jc = self.jc = config.jumpy

    exclude = ('is_first', 'is_last', 'is_terminal', 'reward')
    enc_space = {k: v for k, v in obs_space.items() if k not in exclude}
    dec_space = {k: v for k, v in obs_space.items() if k not in exclude}
    self.enc = rssm.Encoder(enc_space, **config.enc.simple, name='enc')
    self.dyn = rssm.RSSM(act_space, **config.dyn.rssm, name='dyn')
    self.dec = rssm.Decoder(dec_space, **config.dec.simple, name='dec')
    self.feat2tensor = lambda x: jnp.concatenate([
        nn.cast(x['deter']),
        nn.cast(x['stoch'].reshape((*x['stoch'].shape[:-2], -1)))], -1)

    scalar = elements.Space(np.float32, ())
    binary = elements.Space(bool, (), 0, 2)
    self.rew = embodied.jax.MLPHead(scalar, **config.rewhead, name='rew')
    self.con = embodied.jax.MLPHead(binary, **config.conhead, name='con')

    # Action layout for the macro code: discrete keys one-hot, continuous raw.
    self.akeys = sorted(act_space.keys())
    self.adims = {}
    for k in self.akeys:
      s = act_space[k]
      if s.discrete:
        assert s.shape == (), ('only scalar discrete actions', k, s)
        self.adims[k] = int(s.high) if s.high is not None else int(s.classes)
      else:
        self.adims[k] = int(np.prod(s.shape))
    self.A = sum(self.adims.values())
    self.M = int(jc.dct)
    self.codedim = self.M * self.A

    # Durations, in base units. Policy output x in [-1, 1] maps to
    # log tau in [log tau_lo, log tau_hi]; the same x means the same duration
    # at every control rate.
    self.dt = float(jc.dt)
    self.tau_lo, self.tau_hi = float(jc.tau_lo), float(jc.tau_hi)
    self.dmax = max(1, int(round(self.tau_hi / self.dt)))
    self.gamma = 1 - 1 / float(jc.horizon)  # per base unit

    # Jump model.
    rc = config.dyn.rssm
    self.deter, self.stoch, self.classes = rc.deter, rc.stoch, rc.classes
    # Jump model, 12-14 uncertainty version. Same state as the RSSM (deter,
    # stoch); each of `ens` heads predicts a per-feature Gaussian over the end
    # deter (mean gated like the RSSM GRU so chained states stay in [-1, 1];
    # an ungated residual grew the norm 6 -> 200 over 32 jumps, 12-12) and,
    # through a shared prior net on (mean, log-std), the end stoch. Trained by
    # likelihood, so a feature that cannot be predicted at that jump length
    # gets a wide std and the rest stay sharp (TD-VAE). The next jump gets the
    # log-std as input, so uncertainty carries forward along a chain. Head
    # disagreement is the epistemic term penalised in imagination (eq. 16).
    self.ens = int(jc.get('ens', 1))
    self.prob = bool(jc.get('prob', False))
    self.smin = float(jc.get('sig_min', 1e-3))
    self.nll_beta = float(jc.get('nll_beta', 0.5))
    self.unc_pen = float(jc.get('unc_pen', 0.0))
    self.wrew_tau = bool(jc.get('wrew_tau', False))
    self.expl_mean = bool(jc.get('expl_mean', False))
    self.expl_disc = bool(jc.get('expl_disc', False))
    self.her_const = bool(jc.get('her_const', False))
    self.pen_tau = bool(jc.get('pen_tau', False))
    self.hybrid = bool(jc.get('hybrid', False))
    # Penalty in the manager's task return; default = unc_pen. 0 leaves the
    # manager free to pick goals in unfamiliar regions (where the novelty
    # bonus points) while the worker still avoids uncertain macros.
    upm = jc.get('unc_pen_mgr', -1.0)
    self.unc_pen_mgr = self.unc_pen if float(upm) < 0 else float(upm)
    self.jumps = [nn.MLP(**jc.jump_mlp, name='jump' if e == 0 else f'jump{e}')
                  for e in range(self.ens)]
    self.jump_outs = [
        nn.Linear(3 * self.deter, name='jump_out' if e == 0 else f'jump_out{e}')
        for e in range(self.ens)]
    self.jump_prior = nn.MLP(**jc.jump_mlp, name='jump_prior')
    self.jump_logit = nn.Linear(self.stoch * self.classes, name='jump_logit')
    self.jrew = embodied.jax.MLPHead(scalar, **config.rewhead, name='jrew')
    self.jcon = embodied.jax.MLPHead(binary, **config.conhead, name='jcon')

    # Goal autoencoder (Director): deter -> 8x8 one-hot -> deter.
    gshape = tuple(jc.goal_shape)
    self.gshape = gshape
    gspace = elements.Space(np.float32, gshape, 0, 1)
    self.genc = embodied.jax.MLPHead(
        gspace, 'onehot', **jc.goal_mlp, name='genc')
    self.gdec = embodied.jax.MLPHead(
        elements.Space(np.float32, (self.deter,)), 'mse', **jc.goal_mlp,
        name='gdec')
    # Director's encdec_kl: adaptive weight holding KL(enc || uniform) near
    # goal_kl_target nats. A fixed weight against a reconstruction loss
    # collapses the encoder to uniform codes (h1238, 12-12).
    self.gkl = embodied.jax.AutoAdapt(
        shape=(), impl='mult', target=float(jc.goal_kl_target),
        min=1e-5, max=1.0, init=1.0, name='gkl')

    # Manager over goal codes, worker over macro actions.
    self.mgr = embodied.jax.MLPHead(
        {'goal': gspace}, {'goal': 'onehot'}, **config.policy, name='mgr')
    # macro 'dct': worker emits the M x A cosine code (continuous control).
    # macro 'repeat': worker picks one discrete action held for the jump;
    # exactly the constant-action subset of the same code (12-12: the 40-dim
    # continuous code + argmax gave the pin pad worker no usable gradient).
    self.repeat = jc.get('macro', 'dct') == 'repeat'
    # flat: no goals; the macro policy is trained on the jump model's task
    # reward with gamma^tau discounting (diagnostic for the jump model alone).
    self.flat = bool(jc.get('flat', False))
    # Diagnostic: read imagined reward from the RSSM's one-step reward head
    # at the jump's end state instead of the jump readout (exact for tau=1).
    self.rew_rssm = bool(jc.get('rew_rssm', False))
    self.img_rssm = bool(jc.get('img_rssm', False))
    self.roll = bool(jc.get('roll', False))
    if self.repeat:
      assert len(self.akeys) == 1 and self.act_space[self.akeys[0]].discrete
      self.wkey = 'act'
      wspace = {
          'len': elements.Space(np.float32, (1,), -1, 1),
          'act': elements.Space(np.float32, (self.A,), 0, 1)}
      wout = {'len': 'bounded_normal', 'act': 'onehot'}
    else:
      self.wkey = 'code'
      wspace = {
          'len': elements.Space(np.float32, (1,), -1, 1),
          'code': elements.Space(np.float32, (self.codedim,), -1, 1)}
      wout = {'len': 'bounded_normal', 'code': 'bounded_normal'}
    self.wkr = embodied.jax.MLPHead(wspace, wout, **config.policy, name='wkr')
    self.mval = embodied.jax.MLPHead(scalar, **config.value, name='mval')
    self.wval = embodied.jax.MLPHead(scalar, **config.value, name='wval')
    self.mslow = embodied.jax.SlowModel(
        embodied.jax.MLPHead(scalar, **config.value, name='mslow'),
        source=self.mval, **config.slowvalue)
    self.wslow = embodied.jax.SlowModel(
        embodied.jax.MLPHead(scalar, **config.value, name='wslow'),
        source=self.wval, **config.slowvalue)
    self.mretnorm = embodied.jax.Normalize(**config.retnorm, name='mretnorm')
    self.wretnorm = embodied.jax.Normalize(**config.retnorm, name='wretnorm')
    self.eretnorm = embodied.jax.Normalize(**config.retnorm, name='eretnorm')
    # Exploration critic (Director's expl value): bootstraps the novelty
    # return past the imagined horizon. Without it (the 12-11..12-15 code)
    # the exploration return is truncated after mgr_steps goals.
    self.expl_critic = bool(jc.get('expl_critic', False))
    if self.expl_critic:
      self.evalue = embodied.jax.MLPHead(scalar, **config.value, name='eval')
      self.eslow = embodied.jax.SlowModel(
          embodied.jax.MLPHead(scalar, **config.value, name='eslow'),
          source=self.evalue, **config.slowvalue)

    self.modules = [
        self.dyn, self.enc, self.dec, self.rew, self.con,
        *self.jumps, *self.jump_outs, self.jump_prior, self.jump_logit,
        self.jrew, self.jcon, self.genc, self.gdec,
        self.mgr, self.wkr, self.mval, self.wval]
    if self.expl_critic:
      self.modules.append(self.evalue)
    if jc.get('offline', False):
      # Offline jump-model test: only the jump model is optimized; the
      # 1-step world model is loaded from a finished run and stays frozen.
      self.modules = [
          *self.jumps, *self.jump_outs, self.jump_prior, self.jump_logit,
          self.jrew, self.jcon]
    self.opt = embodied.jax.Optimizer(
        self.modules, self._make_opt(**config.opt), summary_depth=1,
        name='opt')

    scales = dict(self.config.loss_scales)
    rec = scales.pop('rec')
    keep = ('dyn', 'rep', 'rew', 'con')
    scales = {k: v for k, v in scales.items() if k in keep}
    scales.update({k: rec for k in dec_space})
    scales.update(dict(jc.loss_scales))
    self.scales = scales
    self.offline = bool(jc.get('offline', False))
    self.diag = bool(jc.get('diag', False))

  # ---------------------------------------------------------------------------
  # Plumbing

  @property
  def policy_keys(self):
    return '^(enc|dyn|dec|gdec|mgr|wkr)/'

  @property
  def ext_space(self):
    spaces = {}
    spaces['consec'] = elements.Space(np.int32)
    spaces['stepid'] = elements.Space(np.uint8, 20)
    if self.config.replay_context:
      spaces.update(elements.tree.flatdict(dict(
          enc=self.enc.entry_space,
          dyn=self.dyn.entry_space,
          dec=self.dec.entry_space)))
    return spaces

  def init_policy(self, batch_size):
    zeros = lambda x: jnp.zeros((batch_size, *x.shape), x.dtype)
    hrl = dict(
        goal=jnp.zeros((batch_size, self.deter), f32),
        code=jnp.zeros((batch_size, self.codedim), f32),
        dur=jnp.zeros((batch_size,), i32),
        step=jnp.zeros((batch_size,), i32),
        jumps=jnp.full((batch_size,), int(self.jc.wkr_jumps), i32))
    return (
        self.enc.initial(batch_size),
        self.dyn.initial(batch_size),
        self.dec.initial(batch_size),
        jax.tree.map(zeros, self.act_space),
        hrl)

  def init_train(self, batch_size):
    zeros = lambda x: jnp.zeros((batch_size, *x.shape), x.dtype)
    return (
        self.enc.initial(batch_size),
        self.dyn.initial(batch_size),
        self.dec.initial(batch_size),
        jax.tree.map(zeros, self.act_space))

  def init_report(self, batch_size):
    return self.init_train(batch_size)

  # ---------------------------------------------------------------------------
  # Macro-action codec

  def _actvec(self, act):
    """Dict of actions [..] -> float vector [..., A]."""
    parts = []
    for k in self.akeys:
      x = act[k]
      if self.act_space[k].discrete:
        parts.append(jax.nn.one_hot(x, self.adims[k], dtype=f32))
      else:
        parts.append(f32(x).reshape((*x.shape[:x.ndim - len(
            self.act_space[k].shape)], -1)))
    return jnp.concatenate(parts, -1)

  def _basis(self, dur, j):
    """cos(pi m u_j), u_j = (j + .5) / dur. dur, j: [...]. -> [..., M]."""
    u = (f32(j) + 0.5) / jnp.maximum(f32(dur), 1.0)
    m = jnp.arange(self.M, dtype=f32)
    return jnp.cos(jnp.pi * m * u[..., None])

  def _code_scale(self):
    """Per-(m, a) affine map raw coefficient -> [-1, 1]: code = raw * s + b."""
    s = np.full((self.M, self.A), 0.5, np.float32)
    b = np.zeros((self.M, self.A), np.float32)
    off = 0
    for k in self.akeys:
      d = self.adims[k]
      if self.act_space[k].discrete:
        s[0, off:off + d], b[0, off:off + d] = 2.0, -1.0
      else:
        s[0, off:off + d] = 1.0
      off += d
    return jnp.asarray(s), jnp.asarray(b)

  def encode_macro(self, avec, dur):
    """avec: [N, Dmax, A] (positions >= dur ignored); dur: [N] int >= 1.

    Returns code [N, M * A] in [-1, 1].
    """
    N, Dm, _ = avec.shape
    j = jnp.arange(Dm)[None, :].repeat(N, 0)
    basis = self._basis(dur[:, None], j)  # [N, Dm, M]
    mask = f32(j < dur[:, None])[..., None]
    raw = jnp.einsum('njm,nja->nma', basis * mask, avec)
    w = jnp.where(jnp.arange(self.M) == 0, 1.0, 2.0)[None, :, None]
    raw = raw * w / jnp.maximum(f32(dur), 1.0)[:, None, None]
    raw = raw * f32(jnp.arange(self.M)[None, :, None] < dur[:, None, None])
    s, b = self._code_scale()
    code = jnp.clip(raw * s + b, -1.0, 1.0)
    return code.reshape((N, -1))

  def decode_step(self, code, dur, j):
    """code [B, M*A], dur, j [B] -> action dict for step j of the macro."""
    s, b = self._code_scale()
    raw = (code.reshape((-1, self.M, self.A)) - b) / s
    raw = raw * f32(jnp.arange(self.M)[None, :, None] < dur[:, None, None])
    vec = jnp.einsum('bm,bma->ba', self._basis(dur, j), raw)
    out, off = {}, 0
    for k in self.akeys:
      d = self.adims[k]
      part = vec[:, off:off + d]
      if self.act_space[k].discrete:
        out[k] = jnp.argmax(part, -1).astype(self.act_space[k].dtype)
      else:
        sp = self.act_space[k]
        out[k] = jnp.clip(part, sp.low, sp.high).reshape(
            (-1, *sp.shape)).astype(sp.dtype)
      off += d
    return out

  def _len2dur(self, x):
    """Worker length output x in [-1, 1] -> (steps int >= 1, tau base units)."""
    lo, hi = math.log(self.tau_lo), math.log(self.tau_hi)
    tau = jnp.exp(lo + (f32(x) + 1) / 2 * (hi - lo))
    dur = jnp.clip(jnp.round(tau / self.dt), 1, self.dmax).astype(i32)
    return dur, f32(dur) * self.dt

  def _dur2len(self, dur):
    lo, hi = math.log(self.tau_lo), math.log(self.tau_hi)
    tau = jnp.maximum(f32(dur) * self.dt, 1e-6)
    return jnp.clip(2 * (jnp.log(tau) - lo) / (hi - lo) - 1, -1, 1)

  def _wcode(self, wact, dur):
    """Worker sample -> macro code [N, M*A]."""
    if not self.repeat:
      return f32(wact['code'])
    a = f32(wact['act'])
    avec = jnp.repeat(a[:, None], self.dmax, 1)
    return self.encode_macro(avec, dur)

  def realize(self, code, dur):
    """Project a code onto the macros the env can execute: decode every step
    (argmax for discrete actions, clip for continuous) and re-encode. The jump
    model only ever sees realizable codes, so the worker cannot drive it off
    the data with codes no action sequence produces (h1318: imagined reward
    1.9/goal vs 0.003 real)."""
    Dm = self.dmax
    dec = jax.vmap(lambda j: self.decode_step(
        code, dur, jnp.full_like(dur, j)))(jnp.arange(Dm))
    avec = self._actvec(jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), dec))
    return self.encode_macro(avec, dur)

  def _macro_in(self, code, tau):
    lo, hi = math.log(self.tau_lo), math.log(self.tau_hi)
    ell = 2 * (jnp.log(jnp.maximum(tau, 1e-6)) - lo) / (hi - lo) - 1
    return jnp.concatenate([f32(code), f32(ell)[..., None]], -1)

  # ---------------------------------------------------------------------------
  # Jump model and goals

  def _lsin(self, lsig):
    """Log-std as a network input: 0 for a sure (real) state, 1 at std 1."""
    return (f32(lsig) - math.log(self.smin)) / -math.log(self.smin)

  def _lsig0(self, deter):
    return jnp.full(deter.shape, math.log(self.smin), f32)

  def jump_heads(self, deter, lsig, stoch, macro):
    """All heads. Returns mean, log-std of the end deter: [E, ..., D] each."""
    x = nn.cast(jnp.concatenate([
        f32(deter), self._lsin(lsig), self._stoch_flat(stoch), f32(macro)], -1))
    mus, lss = [], []
    for mlp, out in zip(self.jumps, self.jump_outs):
      cand, upd, raw = jnp.split(f32(out(mlp(x))), 3, -1)
      upd = jax.nn.sigmoid(upd - 1)
      mus.append(upd * jnp.tanh(cand) + (1 - upd) * f32(deter))
      if self.prob:
        sig = jnp.minimum(jax.nn.softplus(raw - 2) + self.smin, 1.0)
        lss.append(jnp.log(sig))
      else:
        lss.append(jnp.full_like(cand, math.log(self.smin)))
    return jnp.stack(mus, 0), jnp.stack(lss, 0)

  def _prior_logit(self, mu, lsig):
    x = nn.cast(jnp.concatenate([f32(mu), self._lsin(lsig)], -1))
    logit = f32(self.jump_logit(self.jump_prior(x)))
    return logit.reshape((*logit.shape[:-1], self.stoch, self.classes))

  def _pick(self, x, e):
    """x [E, *e.shape, ...], e int -> [*e.shape, ...]."""
    oh = jnp.moveaxis(jax.nn.one_hot(e, self.ens, dtype=f32), -1, 0)
    oh = oh.reshape((*oh.shape, *([1] * (x.ndim - oh.ndim))))
    return (oh * f32(x)).sum(0)

  def _rand_head(self, shape):
    return jax.random.randint(nj.seed(), shape, 0, self.ens)

  def _sample_h(self, mu, lsig):
    if not self.prob:
      return mu
    eps = jax.random.normal(nj.seed(), mu.shape, f32)
    return jnp.clip(mu + jnp.exp(lsig) * eps, -1.0, 1.0)

  def _disagree(self, mus):
    if self.ens < 2:
      return jnp.zeros(mus.shape[1:-1], f32)
    return mus.std(0).mean(-1)

  def _hloss(self, mu, lsig, target):
    """beta-NLL (Seitzer et al. 2022) of the end deter, mean over features;
    plain MSE when the jump is deterministic."""
    err = (sg(target) - mu) ** 2
    if not self.prob:
      return err.mean(-1)
    var = jnp.exp(2 * lsig)
    nll = 0.5 * (err / var + 2 * lsig)
    return (sg(var ** self.nll_beta) * nll).mean(-1)

  def _zdist(self, logit):
    out = embodied.jax.outs.OneHot(logit, self.config.dyn.rssm.unimix)
    return embodied.jax.outs.Agg(out, 1, jnp.sum)

  def jump_step(self, deter, lsig, stoch, macro):
    """Imagination step from a (possibly uncertain) state: one random head,
    sampled end state, readouts conditioned on it, head disagreement."""
    mus, lss = self.jump_heads(deter, lsig, stoch, macro)
    e = self._rand_head(deter.shape[:-1])
    mu, ls = self._pick(mus, e), self._pick(lss, e)
    h = self._sample_h(mu, ls)
    z = sg(self._zdist(self._prior_logit(mu, ls)).sample(nj.seed()))
    rin = self._readin(deter, stoch, macro, h, z, ls)
    if self.rew_rssm:
      rew = f32(self.rew(self.feat2tensor({'deter': h, 'stoch': z}), 1).pred())
    else:
      rew = f32(self.jrew(rin, 1).pred())
    con = f32(self.jcon(rin, 1).prob(1))
    return h, ls, z, rew, con, self._disagree(mus), mu

  def _readin(self, deter, stoch, macro, h1, z1, ls1):
    flat = lambda s: f32(s).reshape((*s.shape[:-2], -1))
    return nn.cast(jnp.concatenate([
        f32(deter), flat(stoch), f32(macro), f32(h1), flat(z1),
        self._lsin(ls1)], -1))

  def goal_decode(self, gcode):
    flat = gcode.reshape((*gcode.shape[:-2], -1))
    return f32(self.gdec(nn.cast(flat), flat.ndim - 1).pred())

  def goal_expl(self, deter):
    """Goal-autoencoder reconstruction error (Director's exploration reward)."""
    code = self.genc(nn.cast(deter), 1).pred()
    rec = self.goal_decode(code)
    return ((rec - f32(deter)) ** 2).mean(-1)

  def _stoch_flat(self, stoch):
    return f32(stoch).reshape((*stoch.shape[:-2], -1))

  def _feat(self, deter, stoch):
    return nn.cast(jnp.concatenate([f32(deter), self._stoch_flat(stoch)], -1))

  # ---------------------------------------------------------------------------
  # Acting

  def policy(self, carry, obs, mode='train'):
    (enc_carry, dyn_carry, dec_carry, prevact, hrl) = carry
    kw = dict(training=False, single=True)
    reset = obs['is_first']
    enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
    dyn_carry, dyn_entry, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, **kw)
    dec_entry = {}
    deter, stoch = feat['deter'], feat['stoch']
    fin = self._feat(deter, stoch)
    B = reset.shape[0]
    W = int(self.jc.wkr_jumps)

    need_jump = reset | (hrl['step'] >= hrl['dur'])
    need_goal = need_jump & (reset | (hrl['jumps'] >= W))

    gcode = sample(self.mgr(fin, bdims=1))['goal']
    goal = jnp.where(need_goal[:, None], self.goal_decode(gcode), hrl['goal'])
    if self.flat:
      goal = jnp.zeros_like(goal)
    win = nn.cast(jnp.concatenate([f32(fin), f32(goal)], -1))
    wact = sample(self.wkr(win, bdims=1))
    dur_new, _ = self._len2dur(wact['len'][:, 0])
    code = jnp.where(need_jump[:, None], self._wcode(wact, dur_new),
                     hrl['code'])
    dur = jnp.where(need_jump, dur_new, hrl['dur'])
    step = jnp.where(need_jump, 0, hrl['step'])
    jumps = jnp.where(need_goal, 1, jnp.where(need_jump, hrl['jumps'] + 1,
                                               hrl['jumps']))
    act = self.decode_step(code, dur, step)
    hrl = dict(goal=goal, code=code, dur=dur, step=step + 1, jumps=jumps)

    out = {}
    out['finite'] = elements.tree.flatdict(jax.tree.map(
        lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
        dict(obs=obs, tokens=tokens, feat=feat)))
    out['log/jump_dur'] = f32(dur) * self.dt
    out['log/new_goal'] = f32(need_goal)
    carry = (enc_carry, dyn_carry, dec_carry, act, hrl)
    if self.config.replay_context:
      out.update(elements.tree.flatdict(dict(
          enc=enc_entry, dyn=dyn_entry, dec=dec_entry)))
    return carry, act, out

  # ---------------------------------------------------------------------------
  # Training

  def train(self, carry, data):
    carry, obs, prevact, stepid = self._apply_replay_context(carry, data)
    enc_carry, dyn_carry, dec_carry = carry
    reset = obs['is_first']
    B, L = reset.shape
    Wn = min(int(self.jc.window), L)

    # No-gradient pass over the whole sequence.
    _, _, tokens = self.enc(enc_carry, obs, reset, training=False)
    end_carry, entries, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, training=False)
    ng = sg(dict(deter=f32(feat['deter']), stoch=f32(feat['stoch']),
                 logit=f32(feat['logit'])))

    # Gradient window = last Wn steps, started from the no-grad state.
    cut = L - Wn
    if cut > 0:
      wcarry = nn.cast(dict(deter=ng['deter'][:, cut - 1],
                            stoch=ng['stoch'][:, cut - 1]))
    else:
      wcarry = dyn_carry
    win = lambda x: x[:, cut:]
    wobs = jax.tree.map(win, obs)
    wprev = jax.tree.map(win, prevact)
    wcarry = (enc_carry, wcarry, dec_carry)

    metrics, (outs, mets) = self.opt(
        self.loss, wcarry, wobs, wprev, ng, obs, prevact,
        training=True, has_aux=True)
    metrics.update(mets)
    if not self.offline:
      self.mslow.update()
      self.wslow.update()
      if self.expl_critic:
        self.eslow.update()

    out = {}
    if self.config.replay_context:
      updates = elements.tree.flatdict(dict(
          stepid=stepid, enc={}, dyn=dict(
              deter=nn.cast(ng['deter']), stoch=nn.cast(ng['stoch'])), dec={}))
      out['replay'] = updates
    carry = (enc_carry, sg(end_carry), dec_carry,
             {k: data[k][:, -1] for k in self.act_space})
    return carry, out, metrics

  def loss(self, carry, obs, prevact, ng, fobs, fprev, training):
    enc_carry, dyn_carry, dec_carry = carry
    jc = self.jc
    reset = obs['is_first']
    B, T = reset.shape
    losses, metrics = {}, {}

    if self.offline:
      # Offline jump-model test: the 1-step world model is frozen (loaded from
      # a finished run); only the jump model trains, on the no-grad states.
      jl, jm = self._jump_loss(ng, fobs, fprev)
      if int(self.jc.get('chain', 0)) > 1:
        cl, cm = self._chain_loss(ng, fobs, fprev)
        jl.update(cl)
        jm.update(cm)
      jm.update(self._offline_eval(ng, fobs, fprev))
      total = 0.0
      for k, v in jl.items():
        jm[f'loss/{k}'] = v.mean()
        total = total + v.mean() * self.scales[k]
      return total, ({}, jm)

    # --- World model (gradient window), as DreamerV3.
    enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
    dyn_carry, _, los, repfeat, mets = self.dyn.loss(
        dyn_carry, tokens, prevact, reset, training)
    losses.update(los)
    metrics.update({f'wm/{k}': v for k, v in mets.items()})
    dec_carry, _, recons = self.dec(dec_carry, repfeat, reset, training)
    inp = self.feat2tensor(repfeat)
    losses['rew'] = self.rew(inp, 2).loss(obs['reward'])
    losses['con'] = self.con(inp, 2).loss(f32(~obs['is_terminal']))
    for key, recon in recons.items():
      space, value = self.obs_space[key], obs[key]
      target = f32(value) / 255 if isimage(space) else value
      losses[key] = recon.loss(sg(target))

    # --- Jump pairs from the no-grad states of the full sequence.
    jl, jm = self._jump_loss(ng, fobs, fprev)
    if int(self.jc.get('chain', 0)) > 1:
      cl, cm = self._chain_loss(ng, fobs, fprev)
      jl.update(cl)
      jm.update(cm)
    if self.diag:
      jm.update(self._offline_eval(ng, fobs, fprev))
    losses.update(jl)
    metrics.update(jm)

    # --- Goal autoencoder on window states.
    gd = sg(f32(repfeat['deter'])).reshape((B * T, -1))
    gdist = self.genc(nn.cast(gd), 1)
    gcode = gdist.sample(nj.seed())
    grec = self.goal_decode(gcode)
    # Summed over dims like Director's mse head; /rec is per-dim for logging.
    losses['goal_rec'] = ((grec - gd) ** 2).sum(-1).reshape((B, T))
    uni = float(np.prod(self.gshape[:-1])) * math.log(self.gshape[-1])
    gkl = (uni - gdist.entropy()).reshape((B, T))
    losses['goal_kl'], km = self.gkl(gkl, update=training)
    metrics['goal/rec'] = losses['goal_rec'].mean() / self.deter
    metrics['goal/kl'] = km['mean']
    metrics['goal/kl_scale'] = km['scale_mean']
    gmode = self.genc(nn.cast(gd), 1).pred()
    metrics['goal/self_cos'] = cosine_max(sg(self.goal_decode(gmode)), gd).mean()

    # --- Imagination: mgr_steps goals x wkr_jumps jumps.
    il, im = self._imagine_loss(repfeat, training, obs)
    losses.update(il)
    metrics.update(im)

    # Reduce everything to scalars with the scales.
    total = 0.0
    for k, v in losses.items():
      metrics[f'loss/{k}'] = v.mean()
      total = total + v.mean() * self.scales[k]
    outs = {}
    return total, (outs, metrics)

  def _macro_at(self, prevact, t0, dur, dmax):
    """Real macro starting at state t0 [B, P] with dur [B, P] steps.
    Actions a_t..a_{t+D-1} = prevact[t+1..t+D]."""
    B, P = t0.shape
    L = prevact[self.akeys[0]].shape[1]
    offs = jnp.arange(1, dmax + 1)
    idx = jnp.clip(t0[..., None] + offs, 0, L - 1)
    bidx = jnp.arange(B)[:, None, None]
    avec = self._actvec({k: x[bidx, idx] for k, x in prevact.items()})
    code = self.encode_macro(avec.reshape((B * P, dmax, -1)),
                             dur.reshape(-1)).reshape((B, P, -1))
    return self._macro_in(code, f32(dur) * self.dt)

  def _end_losses(self, mus, lss, h1, logit1):
    """Per-head likelihood of the real end state, averaged over heads."""
    hl = self._hloss(mus, lss, h1[None]).mean(0)
    lp = self._prior_logit(mus, lss)
    post = self._zdist(sg(jnp.broadcast_to(logit1, lp.shape)))
    kl = post.kl(self._zdist(lp))
    kl_c = jnp.maximum(kl, float(self.config.dyn.rssm.free_nats)).mean(0)
    return hl, kl_c, kl.mean(0), lp

  def _chain_loss(self, ng, obs, prevact):
    """K chained jumps of one duration from a real start, each from the
    previous PREDICTED (sampled) state and its log-std, scored by likelihood
    of the real state at its end. Teaches the jump to start from its own
    uncertain predictions and to widen its std along the chain."""
    jc = self.jc
    B, L = obs['is_first'].shape
    K, P = int(jc.chain), int(jc.chain_pairs)
    dmax = max(1, min(self.dmax, (L - 1) // K))
    u = jax.random.uniform(nj.seed(), (B, P))
    dur = jnp.clip(jnp.floor(jnp.exp(u * jnp.log(dmax + 1.0))), 1, dmax)
    dur = dur.astype(i32)
    v = jax.random.uniform(nj.seed(), (B, P))
    span = K * dur
    start = jnp.clip(jnp.floor(v * f32(L - span)).astype(i32), 0, L - 1 - span)
    bidx = jnp.arange(B)[:, None, None]
    g = lambda x, t: x[jnp.arange(B)[:, None], t]
    offs = jnp.arange(1, dmax + 1)
    h, z = f32(g(ng['deter'], start)), f32(g(ng['stoch'], start))
    ls = self._lsig0(h)
    alive = jnp.ones((B, P), f32)
    tot, n_tot = 0.0, 0.0
    metrics = {}
    for i in range(K):
      t0 = start + i * dur
      idx = jnp.clip(t0[..., None] + offs, 0, L - 1)
      isf = (obs['is_first'][bidx, idx] & (offs <= dur[..., None])).any(-1)
      alive = alive * (1 - f32(isf))
      macro = self._macro_at(prevact, t0, dur, dmax)
      mus, lss = self.jump_heads(h, ls, z, macro)
      t1 = t0 + dur
      h1 = f32(g(ng['deter'], t1))
      hl, kl_c, kl, lp = self._end_losses(mus, lss, h1, g(ng['logit'], t1))
      tot = tot + (hl + kl_c) * alive
      n_tot = n_tot + alive
      mm = lambda x: (x * alive).sum() / jnp.maximum(alive.sum(), 1)
      e = self._rand_head((B, P))
      mu, lsp = self._pick(mus, e), self._pick(lss, e)
      err = (sg(h1) - sg(mu)) ** 2
      metrics[f'chain/hmse_{i}'] = mm(err.mean(-1))
      metrics[f'chain/kl_{i}'] = mm(kl)
      metrics[f'chain/sig_{i}'] = mm(jnp.exp(sg(lsp)).mean(-1))
      metrics[f'chain/calib_{i}'] = mm((err / jnp.exp(2 * sg(lsp))).mean(-1))
      metrics[f'chain/cov_{i}'] = mm(f32(err < jnp.exp(2 * sg(lsp))).mean(-1))
      metrics[f'chain/rcal_{i}'] = mm(err.mean(-1)) / mm(jnp.exp(2 * sg(lsp)).mean(-1))
      h = self._sample_h(mu, lsp)
      ls = lsp
      z = sg(self._zdist(self._pick(lp, e)).sample(nj.seed()))
    losses = {'jump_chain': tot / float(K)}
    return losses, metrics

  def _jump_loss(self, ng, obs, prevact):
    jc = self.jc
    B, L = obs['is_first'].shape
    P = int(jc.pairs)
    dmax = min(self.dmax, L - 1)
    # Log-uniform duration in [1, dmax], then start uniform in [0, L-1-D].
    u = jax.random.uniform(nj.seed(), (B, P))
    dur = jnp.clip(jnp.floor(jnp.exp(u * jnp.log(dmax + 1.0))), 1, dmax)
    dur = dur.astype(i32)
    v = jax.random.uniform(nj.seed(), (B, P))
    start = jnp.floor(v * f32(L - dur)).astype(i32)
    start = jnp.clip(start, 0, L - 1 - dur)

    # Truncate at the first episode start inside (t, t + D].
    offs = jnp.arange(1, dmax + 1)  # [Dm]
    idx = jnp.clip(start[..., None] + offs, 0, L - 1)  # [B, P, Dm]
    bidx = jnp.arange(B)[:, None, None]
    isf = obs['is_first'][bidx, idx] & (offs <= dur[..., None])
    firstpos = jnp.where(isf.any(-1), jnp.argmax(isf, -1) + 1, dur + 1)
    dur = jnp.minimum(dur, firstpos - 1)
    valid = f32(dur >= 1)
    dur = jnp.maximum(dur, 1)
    inwin = offs <= dur[..., None]  # [B, P, Dm]

    # Targets.
    end = jnp.clip(start + dur, 0, L - 1)
    g = lambda x, t: x[jnp.arange(B)[:, None], t]
    h0, z0 = f32(g(ng['deter'], start)), g(ng['stoch'], start)
    h1, logit1 = f32(g(ng['deter'], end)), g(ng['logit'], end)
    gstep = self.gamma ** self.dt
    rews = f32(obs['reward'])[bidx, idx]
    disc = gstep ** f32(offs - 1)
    R = (rews * disc * inwin).sum(-1)
    term = f32(obs['is_terminal'])[bidx, idx]
    C = jnp.prod(jnp.where(inwin, 1 - term, 1.0), -1)

    macro = self._macro_at(prevact, start, dur, dmax)
    tau = f32(dur) * self.dt
    ls0 = self._lsig0(h0)
    mus, lss = self.jump_heads(h0, ls0, z0, macro)
    hl, kl_c, kl, lp = self._end_losses(mus, lss, h1, logit1)
    # Readouts from one head's sampled end state, as in imagination.
    e = self._rand_head((B, P))
    mu, lsp = self._pick(mus, e), self._pick(lss, e)
    hs = sg(self._sample_h(mu, lsp))
    zs = sg(self._zdist(self._pick(lp, e)).sample(nj.seed()))
    rin = self._readin(h0, z0, macro, hs, zs, sg(lsp))
    rl = self.jrew(rin, 2).loss(sg(R))
    cl = self.jcon(rin, 2).loss(sg(C))

    losses = {
        'jump_kl': kl_c * valid,
        'jump_h': hl * valid,
        'jump_rew': rl * valid,
        'jump_con': cl * valid,
    }
    metrics = {}
    err = (h1 - sg(mu)) ** 2
    hmse = err.mean(-1)
    sig = jnp.exp(sg(lsp)).mean(-1)
    calib = (err / jnp.exp(2 * sg(lsp))).mean(-1)
    dis = self._disagree(sg(mus))
    # Error by duration (base units): <=1, (1, 4], (4, 16], > 16.
    edges = [(0, 1), (1, 4), (4, 16), (16, 1e9)]
    for lo, hi in edges:
      m = valid * f32((tau > lo) & (tau <= hi))
      n = jnp.maximum(m.sum(), 1.0)
      tag = f'{lo}_{int(min(hi, 999))}'
      metrics[f'jump/kl_{tag}'] = (kl * m).sum() / n
      metrics[f'jump/hmse_{tag}'] = (hmse * m).sum() / n
      metrics[f'jump/sig_{tag}'] = (sig * m).sum() / n
      metrics[f'jump/calib_{tag}'] = (calib * m).sum() / n
      metrics[f'jump/dis_{tag}'] = (dis * m).sum() / n
    metrics['jump/dur_mean'] = (tau * valid).sum() / jnp.maximum(valid.sum(), 1)
    metrics['jump/R_mean'] = R.mean()
    # Does the jump depend on the macro? Same starts, macros shuffled across
    # pairs: change in prediction relative to the predicted move itself.
    hps, _ = self.jump_heads(h0, ls0, z0, sg(jnp.roll(macro, 1, 1)))
    move = jnp.abs(sg(mus[0]) - h0).mean()
    metrics['jump/macro_sens'] = jnp.abs(sg(hps[0]) - sg(mus[0])).mean() / (
        move + 1e-8)
    metrics['jump/true_move'] = jnp.abs(h1 - h0).mean()
    # HER for the worker: from s_t, reaching s_{t+D} is done by this macro.
    if self.scales.get('her', 0) and not self.offline:
      code = macro[..., :-1]
      goal = sg(self.goal_decode(self.genc(nn.cast(h1), 2).pred()))
      win = nn.cast(jnp.concatenate([
          f32(h0), self._stoch_flat(z0), goal], -1))
      pol = self.wkr(win, 2)
      tlen = self._dur2len(dur)[..., None] * 0.999
      if self.repeat:
        lead = code.shape[:-1]
        a0 = self.decode_step(
            code.reshape((-1, code.shape[-1])), dur.reshape(-1),
            jnp.zeros((int(np.prod(lead)),), i32))[self.akeys[0]]
        tact = jax.nn.one_hot(a0.reshape(lead), self.A, dtype=f32)
        logp = pol['len'].logp(sg(tlen)) + pol['act'].logp(sg(tact))
        norm = 2.0
        if self.her_const:
          # Only real macros that held one action are repeat-macro labels.
          k0 = self.akeys[0]
          ra = prevact[k0][bidx, idx]  # [B, P, Dm], actions of the macro
          same = (ra == ra[..., :1]) | ~inwin
          logp = logp * f32(same.all(-1))
          metrics['her/const_frac'] = (f32(same.all(-1)) * valid).sum() / (
              jnp.maximum(valid.sum(), 1))
      else:
        logp = (pol['len'].logp(sg(tlen)) +
                pol['code'].logp(sg(jnp.clip(code, -0.999, 0.999))))
        norm = self.codedim + 1.0
      losses['her'] = -logp * valid / norm
      metrics['her/logp'] = logp.mean()
    return losses, metrics

  def _offline_eval(self, ng, obs, prevact):
    """No-gradient diagnostics for the offline test. For jump lengths of 1, 4
    and 16 base units: chain K=8 real-action macros from a real start, each
    from the previous sampled prediction, and compare with rolling the 1-step
    RSSM forward with the same actions. Per chain position: error, std,
    calibration (error / variance, 1 = honest), error on the sharpest vs the
    widest half of features, z KL, head disagreement for real vs random
    macros (epistemic signal), and reward readout error at the first jump."""
    B, L = obs['is_first'].shape
    K, P = 8, 4
    D = self.deter
    g = lambda x, t: x[jnp.arange(B)[:, None], t]
    bidx = jnp.arange(B)[:, None, None]
    gstep = self.gamma ** self.dt
    mets = {}
    for tau in (1, 4, 16):
      d = max(1, int(round(tau / self.dt)))
      if K * d > L - 1 or d > self.dmax:
        continue
      span = K * d
      v = jax.random.uniform(nj.seed(), (B, P))
      start = jnp.floor(v * (L - span)).astype(i32)
      start = jnp.clip(start, 0, L - 1 - span)
      sidx = start[..., None] + jnp.arange(1, span + 1)
      valid = 1 - f32(obs['is_first'][bidx, sidx].any(-1))
      mm = lambda x: (x * valid).sum() / jnp.maximum(valid.sum(), 1)
      h, z = f32(g(ng['deter'], start)), f32(g(ng['stoch'], start))
      ls = self._lsig0(h)
      # 1-step RSSM rollout with the real actions.
      acts = {k: x[bidx, sidx].reshape((B * P, span))
              for k, x in prevact.items()}
      carry = nn.cast(dict(deter=h.reshape((B * P, D)),
                           stoch=z.reshape((B * P, self.stoch, self.classes))))
      _, rfeat, _ = self.dyn.imagine(carry, acts, span, False)
      rh = f32(sg(rfeat['deter'])).reshape((B, P, span, D))
      dfull = jnp.full((B, P), d, i32)
      for i in range(K):
        t0 = start + i * d
        t1 = t0 + d
        macro = self._macro_at(prevact, t0, dfull, d)
        mus, lss = self.jump_heads(h, ls, z, macro)
        mus, lss = sg(mus), sg(lss)
        e = self._rand_head((B, P))
        mu, lsp = self._pick(mus, e), self._pick(lss, e)
        lp = sg(self._prior_logit(mu, lsp))
        h1 = f32(g(ng['deter'], t1))
        err = (h1 - mu) ** 2
        var = jnp.exp(2 * lsp)
        med = jnp.median(lsp, -1, keepdims=True)
        sharp = f32(lsp <= med)
        pre = f'off{tau}/'
        if i in (0, 1, 3, 7):
          mets[pre + f'mse_{i + 1}'] = mm(err.mean(-1))
          mets[pre + f'roll_{i + 1}'] = mm(((h1 - rh[:, :, (i + 1) * d - 1]) ** 2).mean(-1))
          mets[pre + f'sig_{i + 1}'] = mm(jnp.exp(lsp).mean(-1))
          mets[pre + f'calib_{i + 1}'] = mm((err / var).mean(-1))
          mets[pre + f'cov_{i + 1}'] = mm(f32(err < var).mean(-1))
          mets[pre + f'rcal_{i + 1}'] = mm(err.mean(-1)) / mm(var.mean(-1))
          mets[pre + f'mse_sharp_{i + 1}'] = mm((err * sharp).sum(-1) / sharp.sum(-1))
          mets[pre + f'mse_wide_{i + 1}'] = mm((err * (1 - sharp)).sum(-1) / (1 - sharp).sum(-1))
          post = self._zdist(g(ng['logit'], t1))
          mets[pre + f'kl_{i + 1}'] = mm(post.kl(self._zdist(lp)))
          mets[pre + f'dis_{i + 1}'] = mm(self._disagree(mus))
        if i == 0:
          rnd = jax.random.uniform(nj.seed(), macro.shape, f32, -1, 1)
          rnd = rnd.at[..., -1].set(macro[..., -1])
          mr, _ = self.jump_heads(h, ls, z, rnd)
          mets[pre + 'dis_randmacro'] = mm(self._disagree(sg(mr)))
          idx = t0[..., None] + jnp.arange(1, d + 1)
          R = (f32(obs['reward'])[bidx, idx] * gstep ** jnp.arange(d)).sum(-1)
          zs = self._zdist(lp).sample(nj.seed())
          hs = self._sample_h(mu, lsp)
          rp = f32(self.jrew(self._readin(h, z, macro, hs, zs, lsp), 2).pred())
          hit = f32(R > 0.1)
          mets[pre + 'rew_err'] = mm(jnp.abs(rp - R))
          mets[pre + 'rew_err_hit'] = (jnp.abs(rp - R) * hit * valid).sum() / jnp.maximum((hit * valid).sum(), 1)
        h = self._sample_h(mu, lsp)
        ls = lsp
        z = self._zdist(lp).sample(nj.seed())
    return jax.tree.map(sg, mets)

  def _imagine_loss(self, repfeat, training, robs=None):
    if not self.hybrid:
      return self._imagine_core(repfeat, training, robs)
    # Hybrid (12-16): the worker learns from macros executed step by step in
    # the RSSM (jroll, short and exact; h2215 learns pin pad that way), the
    # manager from the jump model's long-horizon imagination. Both passes
    # use the same policies; each keeps only its own losses.
    old = self.roll
    self.roll = True
    lw, mw = self._imagine_core(repfeat, training, robs)
    self.roll = False
    lm, mm = self._imagine_core(repfeat, training, robs)
    self.roll = old
    losses = {k: v for k, v in lw.items() if k.startswith('wkr')}
    losses.update({k: v for k, v in lm.items() if not k.startswith('wkr')})
    metrics = dict(mm)
    metrics.update({k: v for k, v in mw.items() if k.startswith('wkr/')})
    metrics.update({'jmp_' + k: v for k, v in mm.items() if k.startswith('wkr/')})
    return losses, metrics

  def _imagine_core(self, repfeat, training, robs=None):
    jc = self.jc
    H, W = int(jc.mgr_steps), int(jc.wkr_jumps)
    B, T = repfeat['deter'].shape[:2]
    N = B * T
    deter0 = sg(f32(repfeat['deter'])).reshape((N, -1))
    stoch0 = sg(f32(repfeat['stoch'])).reshape((N, self.stoch, self.classes))

    def step(carry, j):
      deter, lsig, stoch, goal, gcode = carry
      fin = self._feat(deter, stoch)
      mdist = self.mgr(fin, 1)
      newcode = sg(mdist['goal'].sample(nj.seed()))
      isnew = (j % W) == 0
      gcode = jnp.where(isnew, newcode, gcode)
      goal = jnp.where(isnew, sg(self.goal_decode(newcode)), goal)
      if self.flat:
        goal = jnp.zeros_like(goal)
      win = nn.cast(jnp.concatenate([f32(fin), f32(goal)], -1))
      wact = sample(self.wkr(win, 1))
      wact = sg(jax.tree.map(f32, wact))
      dur, tau = self._len2dur(wact['len'][:, 0])
      macro = self._macro_in(
          sg(self.realize(self._wcode(wact, dur), dur)), tau)
      ls1 = self._lsig0(deter)
      dis = jnp.zeros(deter.shape[:-1], f32)
      hmean = None
      if self.roll:
        # Macro executed inside the RSSM: dur base-rate steps of the held
        # action, reward summed with per-step discount, state frozen after
        # dur (fixed dmax-step loop, masked). No jump model in imagination.
        aint = jnp.argmax(wact['act'], -1).astype(i32)
        gstep = self.gamma ** self.dt
        def inner(c, j):
          h, z, acc, cont = c
          _, (f, _) = self.dyn.imagine(
              nn.cast(dict(deter=h, stoch=z)),
              {self.akeys[0]: aint}, 1, training, single=True)
          hn, zn = f32(f['deter']), f32(f['stoch'])
          inp = self.feat2tensor(dict(deter=hn, stoch=zn))
          r = f32(self.rew(inp, 1).pred())
          cn = f32(self.con(inp, 1).prob(1))
          live = f32(j < dur)
          acc = acc + live * cont * (gstep ** f32(j)) * r
          cont = cont * (live * cn + (1 - live))
          h = jnp.where(live[:, None] > 0, hn, h)
          z = jnp.where(live[:, None, None] > 0, zn, z)
          return (h, z, acc, cont), None
        n0 = deter.shape[0]
        (h1, z1, rew, con), _ = nj.scan(
            inner, (f32(deter), f32(stoch), jnp.zeros((n0,), f32),
                    jnp.ones((n0,), f32)),
            jnp.arange(self.dmax), axis=0)
      elif self.img_rssm:
        # Diagnostic (repeat macros, tau = 1 only): step the RSSM itself,
        # i.e. exactly DreamerV3's imagination, instead of the jump model.
        aint = jnp.argmax(wact['act'], -1).astype(i32)
        c1, (f1, _) = self.dyn.imagine(
            nn.cast(dict(deter=deter, stoch=stoch)),
            {self.akeys[0]: aint}, 1, training, single=True)
        h1, z1 = f32(f1['deter']), f32(f1['stoch'])
        inp1 = self.feat2tensor(dict(deter=h1, stoch=z1))
        rew = f32(self.rew(inp1, 1).pred())
        con = f32(self.con(inp1, 1).prob(1))
      else:
        h1, ls1, z1, rew, con, dis, hmean = self.jump_step(
            deter, lsig, stoch, macro)
      h1, ls1, z1, dis = sg(h1), sg(ls1), sg(z1), sg(dis)
      # Epistemic penalty (design eq. 16): head disagreement only.
      # pen_tau: penalty as a rate (x duration), like the rewards. Per jump,
      # a negative cost per jump plus gamma ** tau discounting pays the
      # policy to take the longest jumps (h2212: tau -> 30, entropy -0.8).
      pen = self.unc_pen * dis * (tau if self.pen_tau else 1.0)
      # Goal reward: per jump by default; with wrew_tau, cosine x duration
      # (the integral of Director's per-step reward, same units as the task
      # reward, which the jump readout sums over the jump's steps). Per jump,
      # short jumps collect more goal reward per second.
      gr = cosine_max(goal, h1) * (tau if self.wrew_tau else 1.0)
      wrew = rew - pen if self.flat else gr - pen
      rew = rew - (pen if self.flat else self.unc_pen_mgr * dis)
      # Novelty on the head mean, not on the sampled state: the goal AE only
      # sees real states, so sampled per-feature noise would be paid as
      # novelty (aleatoric noise, against unc_pen). expl_mean False = old.
      expl = self.goal_expl(sg(hmean) if (
          hmean is not None and self.expl_mean) else h1)
      outs = dict(deter=deter, stoch=stoch, goal=goal, gcode=gcode,
                  wlen=wact['len'], wcode=wact[self.wkey], tau=tau,
                  rew=sg(rew), con=sg(con), wrew=sg(wrew), expl=sg(expl),
                  dis=dis, sig=jnp.exp(ls1).mean(-1))
      return (h1, ls1, z1, goal, gcode), outs

    init = (deter0, self._lsig0(deter0), stoch0,
            jnp.zeros((N, self.deter), f32),
            jnp.zeros((N, *self.gshape), f32))
    (hl, _, zl, _, _), tr = nj.scan(step, init, jnp.arange(H * W), axis=0)
    # tr: [J, N, ...] -> [N, J, ...]
    tr = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), tr)
    J = H * W
    alld = jnp.concatenate([tr['deter'], hl[:, None]], 1)  # [N, J+1, D]
    alls = jnp.concatenate([tr['stoch'], zl[:, None]], 1)
    losses, metrics = {}, {}
    lam = float(jc.lam)

    # ----- Worker: segments of W jumps with a fixed goal.
    def seg(x):  # [N, J, ...] -> [N*H, W, ...]
      return x.reshape((N * H, W, *x.shape[2:]))
    # states of segment k: s_{kW .. kW+W}
    segidx = (jnp.arange(H)[:, None] * W + jnp.arange(W + 1)[None])  # [H, W+1]
    sdet = alld[:, segidx].reshape((N * H, W + 1, -1))
    ssto = alls[:, segidx].reshape((N * H, W + 1, self.stoch, self.classes))
    sgoal = tr['goal'][:, ::W].reshape((N * H, -1))
    sgoalr = jnp.repeat(sgoal[:, None], W + 1, 1)
    wfeat = nn.cast(jnp.concatenate([
        f32(self._feat(sdet, ssto)), sgoalr], -1))
    wtau = seg(tr['tau'])
    wrew = seg(tr['wrew'])
    wdisc = (self.gamma ** wtau) * seg(tr['con'])
    self.wval(wfeat[:, :1], 2)  # init params before the slow copy reads them
    wv = f32(self.wslow(wfeat, 2).pred())
    wret = lambda_return(wrew, wdisc, wv, lam)
    wpol = self.wkr(wfeat[:, :W], 2)
    wlogp = (wpol['len'].logp(sg(seg(tr['wlen']))) +
             wpol[self.wkey].logp(sg(seg(tr['wcode']))))
    _, wscale = self.wretnorm(wret, training)
    wadv = (wret - wv[:, :W]) / wscale
    went = wpol['len'].entropy() + wpol[self.wkey].entropy()
    losses['wkr_pol'] = -(wlogp * sg(wadv) + float(jc.wkr_ent) * went)
    wvl = self.wval(wfeat[:, :W], 2).loss(sg(wret))
    losses['wkr_val'] = wvl
    # Replay value loss (DreamerV3's repval): in flat mode the worker critic
    # is the task value, so also fit it to lambda-returns of the real reward
    # along the replay window. This is how DV3 spreads a rare reward before
    # imagination ever reaches it.
    if self.flat and self.scales.get('wkr_repval', 0) and robs is not None:
      rd = sg(f32(repfeat['deter']))
      rs = sg(f32(repfeat['stoch']))
      rfeat = nn.cast(jnp.concatenate([
          f32(self._feat(rd, rs)), jnp.zeros((B, T, self.deter), f32)], -1))
      rv = f32(self.wslow(rfeat, 2).pred())  # [B, T]
      nxt_first = f32(robs['is_first'][:, 1:])
      rrew = f32(robs['reward'][:, 1:]) * (1 - nxt_first)
      rdisc = (self.gamma ** self.dt) * (
          1 - f32(robs['is_terminal'][:, 1:])) * (1 - nxt_first)
      rret = lambda_return(rrew, rdisc, rv, lam)  # [B, T-1]
      rvl = self.wval(rfeat[:, :-1], 2).loss(sg(rret))  # [B, T-1]
      # Pad to [B, T] (zero for the last step) like the other losses.
      losses['wkr_repval'] = jnp.concatenate(
          [rvl, jnp.zeros_like(rvl[:, :1])], 1) * (T / (T - 1))
      metrics['wkr/repval_ret'] = rret.mean()
      metrics['wkr/repval_ret_max'] = rret.max()
    metrics.update({
        'wkr/rew': wrew.mean(), 'wkr/ret': wret.mean(),
        'wkr/end_cos': wrew[:, -1].mean(), 'wkr/ent': went.mean(),
        'wkr/tau_mean': wtau.mean(), 'wkr/scale': wscale,
        'wkr/tau_std': wtau.std(),
        'unc/dis_first': tr['dis'][:, 0].mean(),
        'unc/dis_last': tr['dis'][:, -1].mean(),
        'unc/sig_first': tr['sig'][:, 0].mean(),
        'unc/sig_last': tr['sig'][:, -1].mean()})
    hn = jnp.linalg.norm(alld, axis=-1)
    metrics.update({
        'diag/h_norm_0': hn[:, 0].mean(), 'diag/h_norm_W': hn[:, W].mean(),
        'diag/h_norm_end': hn[:, -1].mean(),
        'diag/goal_norm': jnp.linalg.norm(sgoal, axis=-1).mean(),
        'diag/cos_goal_start': cosine_max(sgoal, sdet[:, 0]).mean(),
        'diag/cos_start_end': cosine_max(sdet[:, 0], sdet[:, -1]).mean(),
        'diag/cos_first_jump': cosine_max(sdet[:, 0], sdet[:, 1]).mean(),
        'diag/wrew_first': wrew[:, 0].mean()})

    # ----- Manager: H steps, each a chain of W jumps.
    gsum = jnp.cumsum(jnp.concatenate([
        jnp.zeros_like(tr['tau'][:, :1]), tr['tau']], 1), 1)  # [N, J+1]
    tstart = gsum[:, :J].reshape((N, H, W))
    t0 = gsum[:, ::W][:, :H]  # [N, H]
    within = tstart - t0[..., None]
    conc = jnp.cumprod(jnp.concatenate([
        jnp.ones_like(tr['con'][:, :1]), tr['con'][:, :-1]], 1), 1)
    rew = tr['rew'].reshape((N, H, W))
    concw = tr['con'].reshape((N, H, W))
    concum = jnp.cumprod(jnp.concatenate([
        jnp.ones_like(concw[..., :1]), concw[..., :-1]], -1), -1)
    R = (self.gamma ** within * concum * rew).sum(-1)
    E = (tr['expl'] * tr['tau']).reshape((N, H, W))
    E = (self.gamma ** within * concum * E if self.expl_disc else E).sum(-1)
    mtau = tr['tau'].reshape((N, H, W)).sum(-1)
    mcon = concw.prod(-1)
    mdisc = (self.gamma ** mtau) * mcon
    mdet = alld[:, ::W]  # [N, H+1, D]
    msto = alls[:, ::W]
    mfeat = self._feat(mdet, msto)
    self.mval(mfeat[:, :1], 2)
    mv = f32(self.mslow(mfeat, 2).pred())
    mret = lambda_return(R, mdisc, mv, lam)
    if self.expl_critic:
      self.evalue(mfeat[:, :1], 2)
      ev = f32(self.eslow(mfeat, 2).pred())
    else:
      ev = jnp.zeros_like(mv)
    eret = lambda_return(E, mdisc, ev, lam)
    _, mscale = self.mretnorm(mret, training)
    _, escale = self.eretnorm(eret, training)
    madv = ((mret - mv[:, :H]) / mscale +
            float(jc.expl_w) * (eret - ev[:, :H]) / escale)
    if self.expl_critic:
      losses['mgr_eval'] = self.evalue(mfeat[:, :H], 2).loss(sg(eret))
      metrics['mgr/eval'] = ev.mean()
    mpol = self.mgr(mfeat[:, :H], 2)
    mcode = tr['gcode'][:, ::W]
    mlogp = mpol['goal'].logp(sg(mcode))
    ment = mpol['goal'].entropy()
    losses['mgr_pol'] = -(mlogp * sg(madv) + float(jc.mgr_ent) * ment)
    losses['mgr_val'] = self.mval(mfeat[:, :H], 2).loss(sg(mret))
    # Manager replay value: discounting is per second (gamma ** tau), so the
    # manager's value V(s) is a function of the state alone, independent of
    # when goals switch, and lambda-returns of the real reward along the
    # replay window (gamma ** dt per step) are targets for the same quantity.
    # This is jrepval for the hierarchy: real reward reaches the manager
    # critic before imagination ever predicts it.
    if (not self.flat and self.scales.get('mgr_repval', 0)
        and robs is not None):
      rd = sg(f32(repfeat['deter']))
      rs = sg(f32(repfeat['stoch']))
      rfeat = self._feat(rd, rs)
      rv = f32(self.mslow(rfeat, 2).pred())
      nxt_first = f32(robs['is_first'][:, 1:])
      rrew = f32(robs['reward'][:, 1:]) * (1 - nxt_first)
      rdisc = (self.gamma ** self.dt) * (
          1 - f32(robs['is_terminal'][:, 1:])) * (1 - nxt_first)
      rret = lambda_return(rrew, rdisc, rv, lam)
      rvl = self.mval(rfeat[:, :-1], 2).loss(sg(rret))
      mrep = jnp.concatenate([rvl, jnp.zeros_like(rvl[:, :1])], 1) * (
          T / (T - 1))
      metrics['mgr/repval_ret'] = rret.mean()
      metrics['mgr/repval_ret_max'] = rret.max()
    else:
      mrep = None
    metrics.update({
        'mgr/R': R.mean(), 'mgr/ret': mret.mean(), 'mgr/expl': E.mean(),
        'mgr/ent': ment.mean(), 'mgr/tau': mtau.mean(), 'mgr/scale': mscale,
        'mgr/horizon_covered': gsum[:, -1].mean()})
    # Reshape all imagination losses to [B, T]-compatible means.
    losses = {k: v.reshape((N, -1)).mean(-1).reshape((B, T))
              for k, v in losses.items()}
    if mrep is not None:
      losses['mgr_repval'] = mrep
    return losses, metrics

  def report(self, carry, data):
    return carry, {}

  def _apply_replay_context(self, carry, data):
    (enc_carry, dyn_carry, dec_carry, prevact) = carry
    carry = (enc_carry, dyn_carry, dec_carry)
    stepid = data['stepid']
    obs = {k: data[k] for k in self.obs_space}
    prepend = lambda x, y: jnp.concatenate([x[:, None], y[:, :-1]], 1)
    prevact = {k: prepend(prevact[k], data[k]) for k in self.act_space}
    if not self.config.replay_context:
      return carry, obs, prevact, stepid
    K = self.config.replay_context
    nested = elements.tree.nestdict(data)
    entries = [nested.get(k, {}) for k in ('enc', 'dyn', 'dec')]
    lhs = lambda xs: jax.tree.map(lambda x: x[:, :K], xs)
    rhs = lambda xs: jax.tree.map(lambda x: x[:, K:], xs)
    rep_carry = (
        self.enc.truncate(lhs(entries[0]), enc_carry),
        self.dyn.truncate(lhs(entries[1]), dyn_carry),
        self.dec.truncate(lhs(entries[2]), dec_carry))
    rep_obs = {k: rhs(data[k]) for k in self.obs_space}
    rep_prevact = {k: data[k][:, K - 1: -1] for k in self.act_space}
    rep_stepid = rhs(stepid)
    first_chunk = (data['consec'][:, 0] == 0)
    carry, obs, prevact, stepid = jax.tree.map(
        lambda normal, replay: nn.where(first_chunk, replay, normal),
        (carry, rhs(obs), rhs(prevact), rhs(stepid)),
        (rep_carry, rep_obs, rep_prevact, rep_stepid))
    return carry, obs, prevact, stepid

  def _make_opt(
      self, lr=4e-5, agc=0.3, eps=1e-20, beta1=0.9, beta2=0.999,
      momentum=True, nesterov=False, wd=0.0, wdregex=r'/kernel$',
      schedule='const', warmup=1000, anneal=0):
    chain = []
    chain.append(embodied.jax.opt.clip_by_agc(agc))
    chain.append(embodied.jax.opt.scale_by_rms(beta2, eps))
    chain.append(embodied.jax.opt.scale_by_momentum(beta1, nesterov))
    if wd:
      pattern = re.compile(wdregex)
      wdmask = lambda params: {k: bool(pattern.search(k)) for k in params}
      chain.append(optax.add_decayed_weights(wd, wdmask))
    sched = optax.constant_schedule(lr)
    if warmup:
      ramp = optax.linear_schedule(0.0, lr, warmup)
      sched = optax.join_schedules([ramp, sched], [warmup])
    chain.append(optax.scale_by_learning_rate(sched))
    return optax.chain(*chain)
