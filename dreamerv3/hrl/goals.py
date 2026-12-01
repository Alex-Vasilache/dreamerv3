"""Goal-code encoding/decoding and the goal-derived reward signals.

The goal autoencoder maps an RSSM ``deter`` state to a discrete ``(L, C)`` skill
code and back. The manager picks codes; the worker is rewarded for driving
``deter`` toward the decoded goal (``goal_reward_cosine_max``), and the manager
gets an exploration bonus from the autoencoder's own reconstruction error.
"""
import jax
import jax.numpy as jnp
import ninjax as nj

import embodied.jax.nets as nn

from . import goal_mask
from .tensors import goal_reward_cosine_max, imag_reward_pad

f32 = jnp.float32
i32 = jnp.int32
sg = lambda xs, skip=False: xs if skip else jax.lax.stop_gradient(xs)
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)


class ReachCeil(nj.Module):
  """Running ceiling for the goal-reached test (``goal_reach_frac``).

  Holds an EMA of ``cos_max(decode(encode(state)), state)`` on replay states:
  the best match the goal autoencoder can express for the state the agent is
  actually in. ``reached`` compares the goal/state match against a fraction of
  this, so the threshold follows the run's own goal-code quality instead of
  being a per-task constant. A module (not a bare Variable) so the value has a
  ``goal_reach/`` name prefix and travels to the actor with the policy params.
  """

  def __init__(self, rate=0.01):
    self.rate = float(rate)
    self.ceil = nj.Variable(lambda: jnp.ones((), f32), name='ceil')
    # Running self-reconstruction MSE (reference for ``goal_reach_mode: mse``).
    self.mse = nj.Variable(lambda: jnp.zeros((), f32), name='mse')

  def read(self):
    return sg(self.ceil.read())

  def read_mse(self):
    return sg(self.mse.read())

  def update(self, self_cos, training=True, self_mse=None):
    prev = self.ceil.read()
    new = prev + self.rate * (sg(f32(self_cos)).mean() - prev)
    if training:
      self.ceil.write(new)
      if self_mse is not None:
        pm = self.mse.read()
        self.mse.write(pm + self.rate * (sg(f32(self_mse)).mean() - pm))
    return new


class GoalCodeMixin:
  """Goal-code helpers mixed into ``dreamerv3.agent.Agent``."""

  def _running_goal_code(self, skills):
    """The skill code that decodes to the worker goal (the emitted skill).

    ``goal_code`` is still accepted so callers can pass a synthetic seed dict
    (e.g. the current-state encoding used to prime the manager's conditioning
    channel at an episode / imagination boundary)."""
    if isinstance(skills, dict) and 'goal_code' in skills:
      return skills['goal_code']
    return skills['skill'] if isinstance(skills, dict) else skills

  def _encode_goal_code(self, deter, bdims):
    """Encode a ``deter`` vector into a sampled skill code (goal-VAE encoder)."""
    enc = sample(self.goal_enc(sg(deter), bdims))
    return sg(enc['skill'] if isinstance(enc, dict) else enc)

  def _goal_from_skill(self, skills, bdims=1):
    """Decode the running goal code to a ``deter`` goal vector (single batch dim)."""
    code = self._running_goal_code(skills)
    return self._mask_goal(self.goal_dec(code, bdims).pred(), code, bdims)

  def _mask_head_in(self, code):
    """Input of the mask head: the one-hot code (Director AE) or its codebook
    embeddings (VQ AE). The embeddings let the training loss reach the VQ
    encoder through a straight-through estimate; a one-hot from a hard
    quantizer carries no gradient."""
    if self.goal_ae_impl == 'vq':
      return self.goal_dec.codebook.lookup(code)
    return code

  def _attn_weights(self, skills):
    """Soft goal-attention weights ``(..., G)`` (mean 1), or None if off."""
    G = getattr(self, 'mgr_attn_groups', 0)
    if not G or not isinstance(skills, dict) or 'attn' not in skills:
      return None
    z = f32(skills['attn'])
    return jax.nn.softmax(self.mgr_attn_temp * z, -1) * G

  def _attn_apply(self, goal, feat, skills):
    """Scale goal and state by sqrt(w) per group: cosine_max of the results
    is the weighted match (all w = 1 is the plain match)."""
    w = self._attn_weights(skills)
    if w is None:
      return goal, feat
    s = jnp.sqrt(goal_mask.expand_groups(sg(w), goal.shape[-1]))
    return goal * s.astype(goal.dtype), feat * s.astype(feat.dtype)

  def _mask_goal(self, goal, code, bdims):
    """Zero the groups the code marks as ignored (no-op without masking)."""
    groups = getattr(self, 'goal_mask_groups', 0)
    if not groups:
      return goal
    logit = self.goal_mdec(self._mask_head_in(code), bdims).output.logit
    keep = goal_mask.hard_keep(logit)
    return goal * goal_mask.expand_groups(keep, goal.shape[-1]).astype(goal.dtype)

  def _held_goal_deter(self, mgr_skill, update, reset, cached_goal):
    """Decode Z to deter; refresh on manager switch or episode reset, else hold."""
    fresh = sg(self._goal_from_skill(jax.tree.map(sg, mgr_skill), bdims=1))
    refresh = jnp.logical_or(update, reset)
    rshape = refresh.reshape(refresh.shape + (1,) * (fresh.ndim - refresh.ndim))
    return jnp.where(rshape, fresh, cached_goal)

  def _goals_from_skills(self, skills, bdims=2):
    """Batch-decode running goal codes to goal vectors (Director ``dec.mode()``)."""
    s = self._running_goal_code(skills)
    bshape = s.shape[:bdims]
    flat = s.reshape((-1, *s.shape[bdims:]))
    goals = self._mask_goal(self.goal_dec(flat, 1).pred(), flat, 1)
    return goals.reshape(bshape + goals.shape[1:])

  def _feat_from_goal(self, goal):
    """RSSM feat for image decode from a proposed ``deter`` goal vector."""
    goal = nn.cast(goal)
    logit = self.dyn._prior(goal)
    stoch = nn.cast(self.dyn._dist(logit).pred())
    return dict(deter=goal, stoch=stoch, logit=logit)

  def _wkr_goal_reward(self, goals, imgfeat, skills=None):
    """Worker goal reward: ``cosine_max`` between ``goal`` and ``deter`` (Director).

    ``skills`` (the goal's manager command) is needed only for soft goal
    attention, where the match is weighted per group."""
    feat = sg(self.feat2deter(imgfeat))
    goal = sg(goals)
    goal, feat = self._attn_apply(goal, feat, skills)
    groups = getattr(self, 'goal_mask_groups', 0)
    if groups:
      # Score only the kept groups: ignored groups are zero in the goal, so
      # zeroing them in the state removes them from both the dot product and
      # the norms of cosine_max.
      keep = goal_mask.group_keep(goal, groups)
      feat = feat * goal_mask.expand_groups(keep, feat.shape[-1]).astype(feat.dtype)
    cos = goal_reward_cosine_max(goal, feat)
    return imag_reward_pad(cos[:, 1:])

  def _wkr_shaped_reward(self, goals, imgfeat):
    """Potential-based shaping of the worker goal reward (2026-11-28).

    ``goals`` is the goal in force at each step (B, T, D), NOT shifted. The
    reward for the transition into state t is the change in match to the goal
    in force when the action was taken: cos(g[t-1], s[t]) - cos(g[t-1], s[t-1]).
    Within one hold these telescope to cos(g, s_deadline) - cos(g, s_start), so
    the worker's objective is "be at the goal when the hold ends" (HiTS) while
    it still gets a signal every step. Pair with a zero bootstrap at switches."""
    feat = sg(self.feat2deter(imgfeat))
    goal = sg(goals)
    groups = getattr(self, 'goal_mask_groups', 0)
    if groups:
      keep = goal_mask.group_keep(goal, groups)
      feat = feat * goal_mask.expand_groups(keep, feat.shape[-1]).astype(feat.dtype)
    g = goal[:, :-1]
    after = goal_reward_cosine_max(g, feat[:, 1:])
    before = goal_reward_cosine_max(g, feat[:, :-1])
    return imag_reward_pad(after - before)

  def _wkr_deadline_reward(self, cos_rew, switch):
    """HiTS deadline reward from the per-step match ``cos_rew`` (B, T).

    1 where a hold ends (``switch``, step 0 excluded) and the match there is
    >= goal_deadline_frac x the running ceiling, else 0 everywhere."""
    dl = f32(switch).at[:, 0].set(0.0)
    tau = self.goal_deadline_frac * self.goal_reach_ceil.read()
    hit = f32(cos_rew >= tau)
    n = jnp.maximum(dl.sum(), 1.0)
    mets = {'deadline_hit': (hit * dl).sum() / n,
            'deadline_cos': (cos_rew * dl).sum() / n,
            'deadline_tau': tau}
    if getattr(self, 'goal_deadline_graded', False):
      return cos_rew * dl, mets
    return hit * dl, mets

  def _goal_reach_tau(self):
    """Reached threshold on cos_max: ``goal_reach_frac`` x the running ceiling."""
    return self.goal_reach_frac * self.goal_reach_ceil.read()

  def _goal_reached(self, goal, feat, skill=None):
    """Has the state reached the held goal? ``cos_max(goal, deter) >= tau``.

    The same quantity the worker is rewarded for (``_wkr_goal_reward``), so
    "reached" and the worker's objective cannot drift apart. ``goal`` is the
    decoded goal ``(..., D)`` in force BEFORE this step's manager decision;
    returns a bool array of the leading shape. ``goal_reach_mode`` selects the
    test (see ``Agent.__init__``); ``skill`` is the held skill dict, needed
    only when the worker conditions on the code."""
    deter = sg(f32(self.feat2deter(feat)))
    goal = sg(f32(goal))
    if getattr(self, 'mgr_attn_reach', True):
      cos = goal_reward_cosine_max(*self._attn_apply(goal, deter, skill))
    else:
      cos = goal_reward_cosine_max(goal, deter)
    mode = getattr(self, 'goal_reach_mode', 'cos')
    if mode == 'mse':
      err = ((goal - deter) ** 2).mean(-1)
      return err <= self.goal_reach_mse_mult * self.goal_reach_ceil.read_mse()
    if mode == 'done':
      # Worker "done": its critic expects no further gain from pursuing this
      # goal. V(s, g) is the discounted sum of future match rewards; freezing
      # the current match forever is worth cos / (1 - gamma). Stop when the
      # former does not exceed the latter. The low match floor keeps an
      # untrained (zero) critic from ending every hold.
      goal_in = goal if skill is None else self._wkr_goal_in(goal, skill)
      inp = self._feat_goal2tensor(
          feat, goal_in, countdown=jnp.zeros(deter.shape[:-1] + (1,), f32))
      voff, vscale = self.wkr_goal_valnorm.stats()
      v = sg(f32(self.wkr_goal_val(inp, 1).pred()) * vscale + voff)
      gamma = 1.0 - 1.0 / float(self.config.horizon)
      stop = (1.0 - gamma) * v <= cos * (1.0 + self.goal_reach_done_margin)
      return jnp.logical_and(stop, cos >= self._goal_reach_tau())
    return cos >= self._goal_reach_tau()

  def _mgr_expl_reward(self, imgfeat):
    """Manager exploration reward: ``elbo_reward`` with ``adver_impl=squared``.

    Uses per-step goal VAE recon ``((dec.mode() - feat)^2).mean(-1)``; our
    encoder/decoder do not take a separate ``context`` input like Director.
    Returns dense rewards of shape (B, T).
    """
    deter = sg(self.feat2deter(imgfeat))
    encoded = self.goal_enc(deter, 2)
    skill = sample(encoded)
    s = skill['skill'] if isinstance(skill, dict) else skill
    pred = self.goal_dec(s, 2).pred()
    sq = ((pred - deter) ** 2).mean(-1)
    return sq

  def _code_ids(self, feat):
    """Deterministic goal-code index per state, ``(..., L)``.

    ARGMAX, not a sample. ``_mgr_expl_reward`` samples because it wants the
    reconstruction of a drawn code; counting wants the opposite -- the same
    state must always land in the same cell, or the counts measure sampling
    noise instead of visitation. This is also why a badly-reconstructing
    encoder is still usable here: a count needs a consistent LABEL, not an
    accurate description of the state.
    """
    enc = self.goal_enc(sg(self.feat2deter(feat)), 2)
    dist = enc['skill'] if isinstance(enc, dict) else enc
    return jnp.argmax(dist.pred(), -1)

  def _mgr_novel_reward(self, feat):
    """Manager novelty reward: ``1/sqrt(n+eps)`` on the decaying code counts.

    Independent of ``_mgr_expl_reward`` and carried by its own critic. The two
    measure different things -- reconstruction error says the goal autoencoder
    cannot represent this state, the count says the agent has not been here
    lately -- and a state can be either one without being the other. Returns
    dense rewards of shape (B, T).
    """
    return self.code_counts.novelty(self._code_ids(feat))

  def _mgr_novel_update(self, repfeat):
    """Fold the real replay batch into the count memory. Training only.

    Only REAL states update the memory. The reward is queried on the imagined
    rollout too, but imagined states are the world model's guesses -- if those
    counted as visits the manager could suppress its own bonus by imagining its
    way through a region it has never actually reached.
    """
    self.code_counts.update(self._code_ids(repfeat))

  def _mgr_select_update(self, repfeat, weight):
    """Fold the manager's PROPOSED goals into the selection table (UCB only).

    ``downsample=True`` returns one skill per K steps, i.e. one entry per
    manager DECISION rather than one per env step, which is the unit a UCB count
    has to be in. The draws must be SAMPLES for the counts to be on the same
    distribution the candidates come from -- see the comment at the call.

    NOTE these are the manager's untilted SAMPLES, not the UCB-tilted choice
    made during collection: ``_manager_skills_on_sequence`` calls ``_emit_manager``
    without ``explore``, and deliberately so -- running the tilt inside the
    training scan would break the env-rollout-only scoping that keeps the
    REINFORCE gradient unbiased, and would read the selection table in the same
    step that writes it. The consequence is that the table tracks what the
    policy favours rather than what the tilt chose. The main trap still closes
    (the policy's own favourite gets counted, so the manager cannot fixate on
    it), and because the policy is trained on tilted data the loop closes with
    one update of delay.

    These are the goals the current manager would choose at these replay states,
    not the goals actually chosen when the data was collected -- the behaviour
    policy's choices live in the agent carry and never reach replay. For
    discouraging what the manager keeps proposing *now*, the recomputed version
    is arguably the better signal anyway.
    """
    # SAMPLE, not mode. This is not cosmetic: the UCB candidates are policy
    # samples, so the table has to be built from the same distribution or the
    # counts never land where the candidates look. Measured with mode counting
    # (e660-e667, abandoned at ~100k): the table collapsed to ~20 effective
    # cells, candidate bonus sat at 0.72 and the flip rate was pinned at 76%
    # from 12.5k decisions to 500k -- no annealing whatsoever, which is the very
    # pathology the cumulative table exists to avoid. With sampling the bonus
    # falls 0.31 -> 0.08 and the flip rate 93% -> 32% over a 4M run.
    skills = self._manager_skills_on_sequence(
        repfeat, downsample=True, deterministic=False)
    onehot = skills['skill'] if isinstance(skills, dict) else skills
    self.code_counts.update_selected(jnp.argmax(onehot, -1), weight)

  def _code_diag(self, repfeat):
    """Offline diagnostics on the goal-code structure (report_code_diag).

    Tests whether the running-goal-code overwrite is on a meaningful manifold:
      (1) code volatility -- per-block change rate of deterministic codes along
          real trajectories (consecutive steps; host computes the K-step too);
      (2) on-manifold splice test -- take a real code, overwrite a random subset
          of k blocks with blocks from another real state, decode and re-encode,
          and measure the round-trip block mismatch + goal drift as k grows. A
          clean per-block code round-trips (mismatch~0); off-manifold splices do
          not. Returns raw arrays; the driver computes the summary tables host-side."""
    L = int(self.skill_shape[0])
    C = int(self.skill_shape[-1])
    deter = sg(self.feat2deter(repfeat))                  # (B, T, D)
    B, T, D = deter.shape

    def code_onehot(d, bdims):
      enc = self.goal_enc(sg(d), bdims)
      dist = enc['skill'] if isinstance(enc, dict) else enc
      return dist.pred()                                  # (..., L, C) one-hot
    def code_ids(d, bdims):
      return jnp.argmax(code_onehot(d, bdims), -1).astype(i32)

    # (1) deterministic code ids along real trajectories.
    real_ids = code_ids(deter, 2)                         # (B, T, L)

    # (2) splice test on the flattened pool of real codes.
    flat_oh = code_onehot(deter, 2).reshape((B * T, L, C))
    flat_ids = jnp.argmax(flat_oh, -1)                    # (N, L)
    partner = jnp.roll(flat_oh, 1, axis=0)                # a *different* real code
    rk = jax.random.uniform(nj.seed(), (B * T, L))
    rank = jnp.argsort(jnp.argsort(rk, -1), -1)           # random 0..L-1 per row

    real_goal = self.goal_dec(flat_oh, 1).pred()          # (N, D)
    real_norm = jnp.linalg.norm(real_goal, axis=-1) + 1e-8
    rt_real = (code_ids(real_goal, 1) != flat_ids).astype(f32).mean()

    mism, drift = [], []
    for k in range(1, L + 1):
      gate = (rank < k)[..., None]                        # overwrite k random blocks
      spliced = jnp.where(gate, partner, flat_oh)
      goal = self.goal_dec(spliced, 1).pred()             # (N, D)
      rt = code_ids(goal, 1)
      mism.append((rt != jnp.argmax(spliced, -1)).astype(f32).mean())
      drift.append((jnp.linalg.norm(goal - real_goal, axis=-1) / real_norm).mean())

    return {
        'codediag/real_ids': real_ids,                    # (B, T, L)
        'codediag/rt_mismatch_real': rt_real,             # scalar baseline
        'codediag/rt_mismatch_by_k': jnp.stack(mism),     # (L,)
        'codediag/goal_drift_by_k': jnp.stack(drift),     # (L,)
        'codediag/manager_freq': jnp.asarray(
            int(getattr(self, 'manager_sample_freq', 1)), i32),
    }
