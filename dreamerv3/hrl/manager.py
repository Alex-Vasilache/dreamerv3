"""The manager: emitting goal codes, holding them, and rolling them out.

The manager re-decides either every ``manager_sample_freq`` steps (fixed K) or
whenever the hold length it emitted runs out (``variable_goal_length``). These
methods cover one decision (``_emit_manager`` / ``_manager_skill_step``), the
worker's view of a held goal (``_feat_goal2tensor`` and the HiTS countdown), and
the three places a whole trajectory of decisions is produced: imagination
(``_imagine_with_manager``), replay sequences (``_manager_skills_on_sequence``),
and report-time goal proposals (``_propose_goal``).
"""
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

import embodied.jax.nets as nn
import embodied.jax.outs as outs

from . import explore as mgr_explore
from . import goal_ae as goal_ae_mod
from . import goal_mask
from .tensors import (
    aggregate_mgr_cont,
    aggregate_mgr_extr_rew,
    mgr_as_dict,
    skill_switch,
)

f32 = jnp.float32
i32 = jnp.int32
sg = lambda xs, skip=False: xs if skip else jax.lax.stop_gradient(xs)
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
mode = lambda xs: jax.tree.map(lambda x: x.pred(), xs)
concat = lambda xs, a: jax.tree.map(lambda *x: jnp.concatenate(x, a), *xs)


class ManagerMixin:
  """Manager decision/rollout logic mixed into ``dreamerv3.agent.Agent``."""

  def _countdown_budget(self):
    """Duration budget normalizing the worker countdown (HiTS delta_t_max).

    ``goal_duration_fixed`` (pinned holds) caps the REALIZED countdown at that
    constant, not at ``goal_duration_max`` -- ``_duration_steps`` bypasses the
    duration head entirely and always returns ``goal_duration_fixed`` in that
    regime, so a countdown can never exceed it. Launch configs default
    ``goal_duration_max`` to 16 regardless of ``goal_duration_fixed`` (it is
    only ever raised to match ``goal_duration_target``, never lowered), so a
    pinned run at e.g. ``goal_duration_fixed=8`` would otherwise normalize by
    16: the countdown at a fresh switch (the true maximum, 8) would read 0.0
    instead of +1.0, and the worker would never see the top half of the
    intended [-1, 1] range. Currently dormant everywhere (``worker_timed_goals``
    is off in every launched config) but real the moment it's turned on
    together with a pinned hold -- see
    ``test_countdown_budget_uses_the_pinned_hold_not_goal_duration_max``.
    """
    if self.variable_goal_length:
      if self.goal_duration_fixed > 0:
        return float(self.goal_duration_fixed)
      return float(self.goal_duration_max)
    return float(max(1, int(self.manager_sample_freq)))

  def _countdown_norm(self, cd_steps):
    """Map steps-left-including-current to [-1, 1] (HiTS convert_time)."""
    dmax = self._countdown_budget()
    cd = jnp.clip(f32(cd_steps), 0.0, dmax)
    return (2.0 * cd / dmax - 1.0)[..., None]

  def _feat_goal2tensor(self, x, y, countdown=None):
    """Concatenate WM features with goal; supports ``(B, D)`` and ``(B, T, D)`` goals.

    With ``worker_timed_goals``, also appends the normalized countdown until the
    next manager decision ((..., 1), in [-1, 1]). ``countdown=None`` falls back
    to the full budget (+1) — only report/viz rollouts with a held goal use this;
    every training path passes the real countdown."""
    deter = nn.cast(x['deter'])
    stoch = nn.cast(x['stoch'].reshape((*x['stoch'].shape[:-2], -1)))
    if y.ndim == deter.ndim:
      goal = nn.cast(y)
    else:
      goal = nn.cast(y.reshape((*y.shape[:-2], -1)))
    parts = [deter, stoch, goal]
    groups = getattr(self, 'goal_mask_groups', 0)
    if groups and goal.shape[-1] == deter.shape[-1]:
      # The keep pattern, explicitly: zeros in a goal group are how the mask
      # is stored, but the worker should not have to infer that.
      parts.append(nn.cast(goal_mask.group_keep(f32(goal), groups)))
    if self.worker_timed_goals:
      if countdown is None:
        countdown = jnp.ones(deter.shape[:-1] + (1,), f32)
      parts.append(nn.cast(sg(countdown)))
    return jnp.concatenate(parts, -1)

  def _wkr_goal_in(self, goal, skills):
    """Worker goal INPUT: the decoded goal, or the raw code (``worker_goal_input``).

    Only what the worker conditions on changes; its reward stays cosine_max to
    the decoded goal. A ``(..., L, C)`` code is flattened by ``_feat_goal2tensor``."""
    if self.worker_goal_input == 'code':
      return sg(f32(self._running_goal_code(skills)))
    parts = [goal]
    if self.mgr_attn_groups:
      w = self._attn_weights(skills)
      if w is None:
        w = jnp.ones(goal.shape[:-1] + (self.mgr_attn_groups,), f32)
      parts.append(sg(w).astype(goal.dtype))
    if self.mgr_instr:
      if isinstance(skills, dict) and 'instr' in skills:
        c = jax.nn.one_hot(skills['instr'], self.mgr_instr, dtype=goal.dtype)
        if self.mgr_instr_rows > 1:   # (..., R, N) -> concatenated R one-hots
          c = c.reshape(c.shape[:-2] + (self.mgr_instr_rows * self.mgr_instr,))
      else:
        c = jnp.zeros(goal.shape[:-1] + (
            self.mgr_instr_rows * self.mgr_instr,), goal.dtype)
      parts.append(c)
    return jnp.concatenate(parts, -1) if len(parts) > 1 else goal

  def _mgr_input(self, feat, mgr_skill):
    """Manager-policy input: ``feat2tensor(feat)`` plus optional pre-edit conditioning.

    ``mgr_skill['goal_code']`` MUST be the PRE-edit running code Z the manager
    conditions on at this step (the carry *before* ``_advance_mgr_skill`` overwrites
    it). Channels are appended in the fixed order goalcode, decgoal, achieve and are
    all stop-gradient'd, so this adds no gradient path into ``goal_enc``/``goal_dec``
    -- only ``manager_pol``'s own (lazily-sized) first layer consumes them. With every
    flag off this returns exactly ``feat2tensor(feat)`` (bit-identical to before).

    Under ``goal_soft_reuse_adapt`` the goalcode channel is the SOFT
    distribution (``mgr_skill['skill_probs']`` -- the manager's own plain
    softmax, §``_emit_manager``) rather than the collapsed one-hot: a strictly
    richer signal (the one-hot is a lossy argmax of it) that also tells the
    manager how *contested* the last decision was, not just which class won.
    Only this input-side view changes; sampling itself is untouched (direct
    prediction, no recombination)."""
    parts = [self.feat2tensor(feat)]
    if self.mgr_cond_goalcode:
      if self._mgr_needs_skill_probs and 'skill_probs' in mgr_skill:
        code = sg(f32(mgr_skill['skill_probs']))               # (..., L, C) soft
      else:
        code = sg(self._running_goal_code(mgr_skill))          # (..., L, C) previous
      parts.append(code.reshape((*code.shape[:-2], -1)))       # (..., L*C)
    if self.mgr_goal_hist:
      # Last ``mgr_goal_hist`` issued goal codes, most recent first (the goal in
      # force is slot 0); all-zero slots = no goal yet. Missing (replay-value
      # and report paths) = empty history.
      hist = mgr_skill.get('goal_hist') if isinstance(mgr_skill, dict) else None
      lead = parts[0].shape[:-1]
      if hist is None:
        hist = jnp.zeros(
            (*lead, self.mgr_goal_hist,
             *(int(x) for x in self.skill_shape)), f32)
      hist = sg(f32(hist))
      parts.append(hist.reshape((*lead, -1)).astype(parts[0].dtype))
    if self.mgr_abstain:
      # Current state's goal code; MUST stay the last channel (read back by
      # ``_emit_manager`` to fill abstained rows).
      code = self._state_code(feat)
      parts.append(code.reshape((*code.shape[:-2], -1)).astype(parts[0].dtype))
    return jnp.concatenate(parts, -1)

  def _mgr_skill_shape(self):
    """Shape of the manager's ``skill`` sample: (L, C), or (L, C+1) with abstain."""
    shape = tuple(int(x) for x in self.skill_shape)
    if self.mgr_abstain:
      return (shape[0], shape[1] + 1)
    return shape

  def _state_code(self, feat):
    """One-hot goal code of the current state (encoder argmax), stop-gradient."""
    deter = sg(self.feat2deter(feat))
    enc = self.goal_enc(deter, deter.ndim - 1)
    dist = enc['skill'] if isinstance(enc, dict) else enc
    C = int(self.skill_shape[-1])
    return sg(jax.nn.one_hot(jnp.argmax(dist.pred(), -1), C, dtype=f32))

  def _abstain_merge(self, tensor, skill):
    """Merge an (L, C+1) abstain sample with the state code read off ``tensor``."""
    L, C = (int(x) for x in self.skill_shape)
    state = f32(tensor[..., -L * C:]).reshape((*tensor.shape[:-1], L, C))
    skill = f32(skill)
    return sg(skill[..., 1:] + skill[..., :1] * state)

  def _emit_manager(
      self, tensor, bdims, deterministic=False, prev_mgr_skill=None,
      explore=False, imag_state_ids=None, imag_tilt=False, imag_active=None):
    """Sample a manager command from the policy head.

    Under ``goal_soft_reuse_adapt`` the result also carries ``skill_probs`` --
    the manager's own plain softmax over the skill logits -- exposed purely as
    an input/loss signal for the next decision (see ``_mgr_input`` and the
    ``goal_soft_reuse`` loss); sampling itself is untouched (direct
    prediction). ``prev_mgr_skill`` is accepted for call-site symmetry."""
    out = mgr_as_dict(self.manager_pol(tensor, bdims))
    skill_probs = None
    if self.goal_soft_reuse_adapt and 'skill' in out:
      inner = out['skill']
      while not hasattr(inner, 'dist') and hasattr(inner, 'output'):
        inner = inner.output
      skill_probs = jax.nn.softmax(f32(inner.dist.logits), -1)
    result = (mode if deterministic else sample)(out)
    if explore and self.mgr_ucb_c and 'skill' in result and not deterministic:
      # UCB at selection time. Same scoping rule as the jump below and for the
      # same reason: the manager is trained by REINFORCE on its own samples, so
      # tilting the draw anywhere but the environment rollout biases the
      # gradient. Unlike the jump, the tilt stays inside the policy's support --
      # candidates ARE policy samples -- so the log-probabilities do not
      # underflow and the shift is a reweighting rather than a replacement.
      dist = out['skill']
      cands = jnp.stack(
          [dist.sample(nj.seed()) for _ in range(self.mgr_ucb_candidates)], 0)
      # PROPOSAL counts, not visit counts: picking a goal must make it less
      # attractive next time even when the worker never reaches it, or an
      # unreachable goal stays maximally novel forever.
      bonus = self.code_counts.ucb_bonus(jnp.argmax(cands, -1))
      picked, _ = mgr_explore.ucb_pick(
          nj.seed(), cands, f32(bonus), float(self.mgr_ucb_c))
      result = {**result, 'skill': picked}
    if (imag_tilt and getattr(self, 'mgr_ucb_imag_c', 0.0) > 0.0
        and 'skill' in result and not deterministic):
      # UCB INSIDE imagination (ImagCounts). Unlike the environment tilt above,
      # this one deliberately biases the manager's REINFORCE update: the point
      # is to make it try -- and so get feedback on -- goals it has rarely
      # tried in imagination from here. No importance correction: a fully
      # corrected tilt would leave the expected update unchanged.
      dist = out['skill']
      n = int(self.mgr_ucb_imag_candidates)
      cands = jnp.stack([dist.sample(nj.seed()) for _ in range(n)], 0)
      ids = jnp.argmax(cands, -1)                                # (n, B, L)
      sids = (None if imag_state_ids is None else
              jnp.broadcast_to(imag_state_ids, ids.shape))
      # ``imag_active``: whether any rollout decides on this step. The full-
      # resolution counts are too costly to evaluate on the steps that keep
      # their goal; the table ignores it (a lookup is free).
      if isinstance(self.imag_counts, mgr_explore.ImagKDE):
        bonus = f32(self.imag_counts.bonus(ids, sids, active=imag_active))
      else:
        bonus = f32(self.imag_counts.bonus(ids, sids))           # (n, B)
      picked, idx = mgr_explore.ucb_pick(
          nj.seed(), cands, bonus, float(self.mgr_ucb_imag_c))
      logps = f32(jnp.stack([dist.logp(c) for c in cands], 0))
      take = lambda x: jnp.take_along_axis(x, idx[None], 0)[0]
      result = {**result, 'skill': picked}
      self._imag_ucb_step_diag = jnp.stack([
          take(bonus), bonus.mean(0), take(logps) - logps.mean(0)], -1)
    if explore and self.mgr_explore_eps and 'skill' in result:
      # eps-greedy index jump (hrl/explore.py). ONLY reachable from
      # ``_manager_skill_step``, i.e. the environment rollout: the manager is
      # trained by REINFORCE on the log-probability of its own samples, so a
      # jump inside imagination or on the replay sequence would bias the
      # gradient. Here it only changes which states reach the replay buffer.
      classes = int(tuple(int(x) for x in self.skill_shape)[-1])
      result = {**result, 'skill': mgr_explore.apply_jump(
          nj.seed(), result['skill'], float(self.mgr_explore_eps), classes)}
    if skill_probs is not None:
      result = {**result, 'skill_probs': skill_probs}
    if self.mgr_abstain:
      result = {**result, 'goal_code': self._abstain_merge(tensor, result['skill'])}
    return result

  def _ucb_diag(self, repfeat):
    """What the novelty tilt actually does to the manager's choice.

    Two numbers, both measured in-run on the policy's own candidates at real
    states. Every offline estimate of this needed an assumption about where
    candidates land, and each one I tried was wrong in a different direction.

      novelty_gain: bonus of the chosen candidate over the mean bonus of the
        eight. 1.0 means the tilt is inert; higher means it is finding rarer
        goals. Fades on its own as counts even out.
      logp_shift: log-probability of the chosen goal minus the mean over the
        candidates. MUST be <= 0. A positive value means the rule is sharpening
        the policy rather than exploring -- the failure the old
        ``argmax(log pi + c * bonus)`` rule had, which discarded about a quarter
        of the manager's entropy by acting as a best-of-K likelihood filter.
    """
    feat0 = jax.tree.map(lambda x: x[:, 0], repfeat)
    if self._mgr_cond:
      seed_code = self._encode_goal_code(self.feat2deter(feat0), 1)
      tensor = self._mgr_input(feat0, {'goal_code': seed_code})
    else:
      tensor = self.feat2tensor(feat0)
    out = mgr_as_dict(self.manager_pol(tensor, 1))
    if 'skill' not in out:
      return {}
    dist = out['skill']
    cands = jnp.stack(
        [dist.sample(nj.seed()) for _ in range(self.mgr_ucb_candidates)], 0)
    logps = f32(jnp.stack([dist.logp(c) for c in cands], 0))
    bonus = f32(self.code_counts.ucb_bonus(jnp.argmax(cands, -1)))
    _, idx = mgr_explore.ucb_pick(
        nj.seed(), cands, bonus, float(self.mgr_ucb_c))
    take = lambda x: jnp.take_along_axis(x, idx[None], 0)[0]
    return {
        'ucb_novelty_gain': take(bonus).mean() / jnp.maximum(bonus.mean(), 1e-8),
        'ucb_logp_shift': (take(logps) - logps.mean(0)).mean(),
    }

  def _advance_mgr_skill(self, mgr_skill, emit, update, base_code=None):
    """Switch in the freshly emitted manager skill (Director window switch)."""
    del base_code  # accepted for call-site symmetry; plain goals have no running Z
    return self._switch_with_hist(update, emit, mgr_skill)

  def _switch_with_hist(self, update, emit, mgr_skill):
    """``skill_switch`` plus the manager goal history (``mgr_goal_hist``).

    ``goal_hist`` (B, N, L, C) holds the last N issued goal codes, slot 0 = the
    goal in force. It is not part of ``emit``, so it is kept out of the switch
    tree-map; on a switch the freshly issued code is pushed to the front."""
    hist = mgr_skill.get('goal_hist') if isinstance(mgr_skill, dict) else None
    if hist is None:
      return skill_switch(update, emit, mgr_skill)
    base = {k: v for k, v in mgr_skill.items() if k != 'goal_hist'}
    out = skill_switch(update, emit, base)
    new = f32(self._running_goal_code(out))
    pushed = jnp.concatenate([new[:, None], hist[:, :-1]], 1)
    u = jnp.asarray(update)
    u = u.reshape(u.shape + (1,) * (pushed.ndim - u.ndim))
    out['goal_hist'] = jnp.where(u, pushed, hist)
    return out

  def _duration_steps(self, skill):
    """Map the held duration class index to a step count ``p`` in [min, max].

    The manager ``duration`` head is a categorical over ``n_duration_classes``
    classes (index 0..n-1); ``p = goal_duration_min + index``. When
    ``goal_duration_fixed > 0`` the head is bypassed and every decision holds for
    that constant number of steps (control: variable training graph at a fixed K)."""
    idx = skill['duration']
    if self.goal_duration_fixed > 0:
      return jnp.full(jnp.shape(idx), self.goal_duration_fixed, i32)
    return (self.goal_duration_min + idx).astype(i32)

  def _manager_skill_step(self, feat, mgr_skill, mgr_step, reset, deterministic=False):
    """Resample the skill at each manager decision (Director carry switch).

    Fixed K: every ``manager_sample_freq`` steps. Variable goal length: when the
    per-element countdown carried in ``mgr_step`` runs out."""
    # Pull carry-only fields out before any switch tree-map (``emit``/``new_skill``
    # don't carry them, so they must not reach ``skill_switch``).
    sticky_change = mgr_skill.get('last_change_mask')
    cached_goal = mgr_skill.get('goal_deter')
    # Carry-only render caches (held decoded-goal images) must not reach the switch
    # tree-maps either; pull them out and thread them through unchanged. ``policy``
    # refreshes them on a switch.
    img_cache = {k: v for k, v in mgr_skill.items() if k.startswith('goal_img_')}
    strip = {'goal_deter', 'last_change_mask', *img_cache}
    # Pre-switch running code: the "previous goal" reference for the
    # implicit-sparsity CHANGED overlay below, captured before ``skill_switch``/
    # ``_advance_mgr_skill`` overwrite it.
    prev_code = self._running_goal_code(mgr_skill)
    mgr_skill = {k: v for k, v in mgr_skill.items() if k not in strip}
    if 'goal_hist' in mgr_skill:
      r = reset.reshape(reset.shape + (1,) * (mgr_skill['goal_hist'].ndim - 1))
      mgr_skill['goal_hist'] = jnp.where(
          r, jnp.zeros_like(mgr_skill['goal_hist']), mgr_skill['goal_hist'])
    K = max(1, int(self.manager_sample_freq))
    mgr_step = jnp.where(reset, 0, mgr_step)
    if self.variable_goal_length:
      # ``mgr_step`` holds the steps remaining on the current goal; switch when it
      # runs out (and always on the first step after a reset, where it is 0).
      update = mgr_step <= 0
      if self.goal_reach and cached_goal is not None:
        # Reached-or-cap: also re-decide as soon as the held goal is reached.
        # ``cached_goal`` is the decoded goal the worker has been following.
        update = jnp.logical_or(update, self._goal_reached(
            cached_goal, feat, skill=mgr_skill))
    else:
      update = jnp.equal(mgr_step % K, 0)
    # Optionally condition the manager on the PREVIOUS emitted skill (held in
    # ``mgr_skill`` before the switch) so it can deliberately re-emit blocks;
    # falls back to bare feat when no conditioning is enabled.
    mgr_inp = (self._mgr_input(feat, mgr_skill) if self._mgr_cond
               else self.feat2tensor(feat))
    emit = self._emit_manager(
        mgr_inp, 1, prev_mgr_skill=mgr_skill, explore=not deterministic,
        deterministic=deterministic)
    mgr_skill = self._switch_with_hist(update, emit, mgr_skill)
    # Hold the decoded deter across non-switch steps (Z is already held in carry).
    goal = self._held_goal_deter(
        mgr_skill, update, reset,
        cached_goal if cached_goal is not None else jnp.zeros(
            (mgr_skill['skill'].shape[0], int(self.goal_shape[0])), f32))
    mgr_skill['goal_deter'] = goal
    mgr_skill.update(img_cache)  # held frames; policy() refreshes them on switch
    if self.variable_goal_length:
      # On a switch, reload the countdown with the freshly emitted duration p;
      # otherwise tick the held goal down by one.
      p = self._duration_steps(mgr_skill)
      mgr_step = jnp.where(update, p, mgr_step) - 1
    else:
      mgr_step = mgr_step + 1
    # Implicit-sparsity overlay: mark blocks whose class actually CHANGED from the
    # previous goal (argmax(new code) != argmax(pre-switch code)), independent of
    # re-emitting a block with the same value is not highlighted. That reuse is
    # exactly what this overlay exists to surface as "white" (unchanged) blocks.
    # Refresh only on a manager switch (held otherwise, like the goal itself);
    # cleared at the episode boundary.
    changed = f32(jnp.argmax(self._running_goal_code(mgr_skill), -1)
                  != jnp.argmax(prev_code, -1))          # (B, L)
    rr = reset.reshape(reset.shape + (1,) * (changed.ndim - reset.ndim))
    u = update.reshape(update.shape + (1,) * (changed.ndim - update.ndim))
    sticky_change = jnp.where(
        rr, jnp.zeros_like(changed),
        jnp.where(u, changed, sticky_change))
    mgr_skill['last_change_mask'] = sticky_change
    # ``refresh`` marks steps where the goal changed (manager switch or reset); the
    # policy goal-image cache re-renders only on these steps and holds otherwise.
    refresh = jnp.logical_or(update, reset)
    return mgr_skill, goal, mgr_step, refresh

  def _instr_logq(self, deter_prev, deter, goal, instr):
    """log q(instr | s_prev, s, goal) of the instruction classifier, (B, T),
    or (B, T, R) per row when ``mgr_instr_rows`` > 1 (rows are independent).

    Inputs are stop-gradient'd deters and the decoded goal in force when the
    action was taken; the classifier never sees actions."""
    inp = jnp.concatenate(
        [sg(f32(deter_prev)), sg(f32(deter)), sg(f32(goal))], -1)
    dist = self.instr_disc(nn.cast(inp), 2)
    return f32(dist.logp(instr)), dist

  def _instr_bonus(self, deter, goals_prev, skills_prev):
    """Worker bonus for the transition into t under the instruction in force
    at t-1, plus the classifier's loss and accuracy on the same tuples."""
    prev = lambda x: jnp.concatenate([x[:, :1], x[:, :-1]], 1)
    c = skills_prev['instr']
    logq, dist = self._instr_logq(prev(deter), deter, goals_prev, c)
    logn = float(np.log(self.mgr_instr))
    bonus = self.mgr_instr_coef * jnp.clip(logq + logn, -logn, logn)
    acc = f32(jnp.argmax(dist.pred() if dist.pred().ndim == c.ndim + 1
                         else jax.nn.one_hot(dist.pred(), self.mgr_instr), -1) == c)
    if self.mgr_instr_rows > 1:
      # Rows: clip each row, then SUM over rows, so every row pays on the
      # same scale as the single-row channel (total range R * coef * log N).
      # The classifier loss is the factorized NLL (sum over rows); accuracy is
      # the mean over rows.
      bonus, logq, acc = bonus.sum(-1), logq.sum(-1), acc.mean(-1)
    bonus = bonus.at[:, 0].set(0.0)
    return sg(bonus), -logq[:, 1:], acc[:, 1:]

  def _instr_swap_metric(self, imgfeat, goals, skills, stride=4):
    """Swap test: same state and goal, every instruction. Mean KL between the
    worker's action distributions under instruction c and c+1 (0 = the worker
    ignores the instruction). With ``mgr_instr_rows`` > 1 only row 0 is swept;
    the other rows keep their sampled values."""
    feat = jax.tree.map(lambda x: sg(x[:, ::stride]), imgfeat)
    goal = sg(goals[:, ::stride])
    sk = jax.tree.map(lambda x: x[:, ::stride], skills)
    dists = []
    for c in range(self.mgr_instr):
      if self.mgr_instr_rows > 1:
        skc = {**sk, 'instr': sk['instr'].at[..., 0].set(c)}
      else:
        skc = {**sk, 'instr': jnp.full_like(sk['instr'], c)}
      inp = self._feat_goal2tensor(feat, self._wkr_goal_in(goal, skc))
      dists.append(self.pol(inp, 2))
    kls = []
    for c in range(self.mgr_instr):
      a, b = dists[c], dists[(c + 1) % self.mgr_instr]
      kls.append(sum(f32(a[k].kl(b[k])) for k in a))
    return {'instr/swap_kl': jnp.stack(kls).mean()}

  def _mgr_extr_rew(self, rew, con, without_zeros=False):
    """Manager extrinsic reward: WM reward pooled over ``manager_sample_freq`` steps."""
    return aggregate_mgr_extr_rew(
        rew, con, self.manager_sample_freq, without_zeros,
        agg_mode=self.mgr_reward_agg)

  def _mgr_cont(self, con, without_zeros=False):
    """Manager continuation: WM continuation pooled over ``manager_sample_freq`` steps."""
    return aggregate_mgr_cont(con, self.manager_sample_freq, without_zeros)

  def _propose_goal(self, feat, impl):
    """Propose a goal vector from ``start`` state (Director ``propose_goal``)."""
    B = feat['deter'].shape[0]
    if impl == 'manager':
      if self._mgr_cond:
        # Conditioning on: seed the manager's "previous code" channel with the
        # current-state encoding so the input width matches every other
        # manager_pol call site (the lazily-sized first layer is shared).
        base = self._encode_goal_code(self.feat2deter(feat), 1)
        emit = self._emit_manager(
            self._mgr_input(feat, {'goal_code': base}), 1,
            prev_mgr_skill={'goal_code': base})
        code = emit['skill'] if isinstance(emit, dict) else emit
      else:
        emit = self._emit_manager(self.feat2tensor(feat), 1)
        code = emit['skill'] if isinstance(emit, dict) else emit
      return sg(self.goal_dec(code, 1).pred())
    if impl == 'prior':
      logits = jnp.zeros((B,) + tuple(int(x) for x in self.skill_shape), f32)
      prior = outs.OneHot(logits, self._skill_prior_unimix)
      code = prior.sample(nj.seed())
      return sg(self.goal_dec(code, 1).pred())
    if impl == 'replay':
      deter = self.feat2deter(feat)
      perm = jax.random.permutation(nj.seed(), jnp.arange(B))
      target = deter[perm]
      skill = sample(self.goal_enc(target, 1))
      code = skill['skill'] if isinstance(skill, dict) else skill
      return sg(self.goal_dec(code, 1).pred())
    raise NotImplementedError(impl)

  def _worker_policy_fixed_goal(self, goal):
    goal = sg(goal)
    if self.worker_goal_input == 'code':
      # Report rollouts hand over a goal VECTOR; re-encode it to the code the
      # worker is trained on.
      goal = sg(f32(self._encode_goal_code(goal, 1)))
    if self.mgr_attn_groups or self.mgr_instr:
      goal = self._wkr_goal_in(goal, None)   # uniform weights / no instruction
    return lambda feat: sample(
        self.pol(self._feat_goal2tensor(feat, goal), bdims=1))

  def _imag_ucb_state_ids(self, feat):
    """Start-state context for ImagCounts: the SOM code of the decision state.

    Encoded with the goal encoder's MODE (a fixed label, not a sample), stop
    gradient. Only computed when the table has state axes."""
    if not self.imag_counts.state_bins:
      return None
    enc = mode(self.goal_enc(sg(self.feat2deter(feat)), 1))
    code = enc['skill'] if isinstance(enc, dict) else enc
    return jnp.argmax(sg(code), -1).astype(i32)

  def _imagine_with_manager(self, starts, H, training, hist_seed=None):
    """Imagine with the manager skill resampled at the temporal-abstraction boundary.

    Fixed K: resample every ``manager_sample_freq`` steps. Variable goal length:
    resample when the per-element countdown (carry ``remaining``) hits 0, reloading
    it with the freshly emitted duration ``p``. Also returns ``switch_mask``
    (B, H+1) marking the steps where a manager decision was made (aligned with
    ``img_skills``); under fixed K this is the regular every-K boundary."""
    K = max(1, int(self.manager_sample_freq))
    B = jax.tree.leaves(starts)[0].shape[0]
    skill_shape = tuple(int(x) for x in self.skill_shape)
    imag_ucb = getattr(self, 'mgr_ucb_imag_c', 0.0) > 0.0
    # Start with a dummy skill that will be replaced in first step
    mgr_skill = {'skill': jnp.zeros((B, *self._mgr_skill_shape()), f32)}
    if self.mgr_abstain:
      mgr_skill['goal_code'] = jnp.zeros((B, *skill_shape), f32)
    if self._mgr_needs_skill_probs:
      mgr_skill['skill_probs'] = jnp.zeros((B, *skill_shape), f32)
    if self.mgr_goal_hist:
      # Real goal history at each start state (from replay); zeros if absent.
      mgr_skill['goal_hist'] = (
          f32(hist_seed) if hist_seed is not None else
          jnp.zeros((B, self.mgr_goal_hist, *skill_shape), f32))
    seed_code = None
    if self.mgr_cond_goalcode:
      # The body's step-0 emit conditions on the initial (zero) skill; return it
      # as the seed so the train re-derivation reconstructs the same step-0
      # conditioning code (no leakage of the skill the manager is about to emit).
      seed_code = mgr_skill['skill']
    if self.variable_goal_length:
      mgr_skill['duration'] = jnp.zeros((B,), i32)
    if self.mgr_attn_groups:
      mgr_skill['attn'] = jnp.zeros((B, self.mgr_attn_groups), f32)
    if self.mgr_instr:
      mgr_skill['instr'] = jnp.zeros((B, *self._instr_shape), i32)

    def body(carry, _):
      dyn_carry, mgr_skill, step_i, remaining = carry
      feat = dict(deter=dyn_carry['deter'], stoch=dyn_carry['stoch'])
      reached = jnp.zeros((B,), bool)
      if self.variable_goal_length:
        update = remaining <= 0
        if self.goal_reach:
          # Same rule as the real env (``_manager_skill_step``): the goal held
          # coming INTO this state counts as reached if this state matches it.
          # Step 0 holds the zero dummy skill, which is not a goal.
          held = sg(self._goal_from_skill(jax.tree.map(sg, mgr_skill), bdims=1))
          reached = jnp.logical_and(self._goal_reached(
              held, feat, skill=mgr_skill), step_i > 0)
          update = jnp.logical_or(update, reached)
      else:
        update = jnp.equal(step_i % K, 0)
      # The carry's goal_code is the PRE-edit running Z for this step.
      state_ids = self._imag_ucb_state_ids(feat) if imag_ucb else None
      self._imag_ucb_step_diag = jnp.zeros((B, 3), f32)
      emit = self._emit_manager(
          self._mgr_input(feat, mgr_skill), 1, prev_mgr_skill=mgr_skill,
          imag_state_ids=state_ids, imag_tilt=imag_ucb,
          imag_active=jnp.any(update))
      ucb_diag = self._imag_ucb_step_diag
      if state_ids is None:
        state_ids = jnp.zeros((B, skill_shape[0]), i32)
      mgr_skill = self._advance_mgr_skill(mgr_skill, emit, update)
      if self.variable_goal_length:
        p = self._duration_steps(mgr_skill)
        # Countdown = steps left on the current goal INCLUDING this one (= the
        # fresh duration p on a switch step); remaining carries countdown - 1.
        cd_steps = jnp.where(update, p, remaining)
        remaining = cd_steps - 1
      else:
        cd_steps = jnp.broadcast_to(K - (step_i % K), (B,))
      # Match skill to state: decode goal from mgr_skill *after* resampling.
      goal = sg(self._goal_from_skill(jax.tree.map(sg, mgr_skill), bdims=1))
      act = sample(self.pol(self._feat_goal2tensor(
          feat, self._wkr_goal_in(goal, mgr_skill),
          countdown=self._countdown_norm(cd_steps)), 1))
      dyn_carry, (feat_next, act_out) = self.dyn.imagine(
          dyn_carry, act, 1, training, single=True)
      # Fixed K: ``update`` is a scalar (shared step counter); broadcast to (B,) so
      # the scan stacks a batched switch flag. Variable: ``update`` is already (B,).
      switch = jnp.broadcast_to(f32(update), (B,))
      return ((dyn_carry, mgr_skill, step_i + 1, remaining),
              (feat_next, act_out, mgr_skill, switch, i32(cd_steps),
               (i32(state_ids), ucb_diag, f32(reached))))

    if H < 1:
      raise ValueError(f'imagination length must be >= 1, got {H}')
    unroll = H if self.dyn.unroll else 1
    # ``nj.scan(..., axis=1)`` requires ``xs`` with rank >= 2 (it swapaxes 0/1).
    # Match ``rssm.imagine``: empty ``xs``, explicit ``length``, step in carry.
    init_remaining = jnp.zeros((B,), i32)
    ((last_dyn, last_mgr_skill, _, last_remaining),
     (imgfeat, imgact, img_skills, img_switch, img_cd,
      (ucb_state_ids, ucb_diag, img_reached))) = nj.scan(
        body, (starts, mgr_skill, jnp.int32(0), init_remaining), (), H,
        unroll=unroll, axis=1)

    self._imag_ucb_metrics = {}
    if imag_ucb:
      # Count the picks the rollout actually executed (decision steps of the
      # scan; the extra decision at s_H below only feeds the bootstrap).
      dec = img_switch                                           # (B, H)
      picks = jnp.argmax(img_skills['skill'], -1)                # (B, H, L)
      sids = ucb_state_ids if self.imag_counts.state_bins else None
      if training:
        self.imag_counts.update(sg(picks), sg(sids) if sids is not None
                                else None, weights=dec)
        if getattr(self.imag_counts, 'pos_rate', 0.0) > 0:
          self.imag_counts.update_positions(goal_ae_mod.class_positions(self.goal_dec))
      w = dec / jnp.maximum(dec.sum(), 1.0)
      pick_b, cand_b, shift = [(ucb_diag[..., i] * w).sum() for i in range(3)]
      self._imag_ucb_metrics = {
          'pick_bonus': pick_b, 'cand_bonus': cand_b,
          'novelty_gain': pick_b / jnp.maximum(cand_b, 1e-8),
          'logp_shift': shift,
          **self.imag_counts.metrics()}

    # imgfeat is [s1...sH]. imgact is [a0...aH-1]. img_skills is [skill0...skillH-1].
    # We need to sample one more skill at last_dyn (sH) to align with imgfeat prefix starts (s0).
    feat_last = dict(deter=last_dyn['deter'], stoch=last_dyn['stoch'])
    reached_last = jnp.zeros((B,), bool)
    if self.variable_goal_length:
      update_last = last_remaining <= 0
      if self.goal_reach:
        held_last = sg(self._goal_from_skill(
            jax.tree.map(sg, last_mgr_skill), bdims=1))
        reached_last = self._goal_reached(
            held_last, feat_last, skill=last_mgr_skill)
        update_last = jnp.logical_or(update_last, reached_last)
    else:
      update_last = jnp.equal(H % K, 0)
    # (B, H+1) flags aligned with ``switch_mask``: 1 where the switch at that
    # state was triggered by reaching the goal (it may coincide with the cap).
    self._imag_reached = jnp.concatenate(
        [img_reached, f32(reached_last)[:, None]], 1)
    emit_last = self._emit_manager(
        self._mgr_input(feat_last, last_mgr_skill), 1,
        prev_mgr_skill=last_mgr_skill,
        imag_state_ids=(self._imag_ucb_state_ids(feat_last)
                        if imag_ucb and self.imag_counts.state_bins else None),
        imag_tilt=imag_ucb)
    last_mgr_skill = self._advance_mgr_skill(last_mgr_skill, emit_last, update_last)

    img_skills = concat([img_skills, jax.tree.map(lambda x: x[:, None], last_mgr_skill)], 1)
    # switch_mask aligns with img_skills: [switch0...switchH] over H+1 manager steps.
    last_switch = jnp.broadcast_to(f32(update_last), (B,))[:, None]
    switch_mask = jnp.concatenate([img_switch, last_switch], 1)
    # Countdown at position H mirrors the body: fresh duration on a switch, else
    # the carried remaining (which equals countdown_{H-1} - 1).
    if self.variable_goal_length:
      cd_last = jnp.where(
          update_last, self._duration_steps(last_mgr_skill), last_remaining)
    else:
      cd_last = jnp.broadcast_to(K - (H % K), (B,))
    countdowns = jnp.concatenate([img_cd, i32(cd_last)[:, None]], 1)
    # ``seed_code`` is the exact step-0 pre-edit code; the train re-derivation uses it
    # to reconstruct per-step pre-edit codes for the manager-policy conditioning input.
    return imgfeat, imgact, img_skills, seed_code, switch_mask, countdowns

  def _manager_skills_on_sequence(self, repfeat, downsample=False, deterministic=False):
    """K-step manager skills along a ``(B, T)`` feature sequence (replay tail).

    Args:
      repfeat: Feature dict with shape keys, including 'deter': (B, T, ...).
      downsample: If True, only return the skills at every K'th step (i.e., one per K steps),
        instead of repeating them for every timestep.
      deterministic: If True, take the manager's mode (argmax skill) instead of sampling.
        Used by the replay value path so the worker target is not fit against random goals.

    Returns:
      If downsample=False (default): Pytree of (B, T, ...) manager skills; skill held for K timesteps.
      If downsample=True:    Pytree of (B, T//K [+ 1 if T % K !=0], ...) manager skills,
        only at resample steps: timesteps t where t % K == 0.
    """
    K = max(1, int(self.manager_sample_freq))
    T = repfeat['deter'].shape[1]
    feat0 = jax.tree.map(lambda x: x[:, 0], repfeat)
    if self._mgr_cond:
      # Seed the manager's "previous code" channel with the start-state encoding
      # so the first manager_pol call has the same input width as the body
      # (which conditions on the held previous skill).
      seed_code = self._encode_goal_code(self.feat2deter(feat0), 1)
      mgr_skill = self._emit_manager(
          self._mgr_input(feat0, {'goal_code': seed_code}), 1,
          deterministic=deterministic, prev_mgr_skill={'goal_code': seed_code})
    else:
      mgr_skill = self._emit_manager(
          self.feat2tensor(feat0), 1, deterministic=deterministic)

    B = repfeat['deter'].shape[0]
    init_remaining = jnp.zeros((B,), i32)

    def body(carry, t):
      mgr_skill, remaining = carry
      feat = jax.tree.map(lambda x: x[:, t], repfeat)
      if self.variable_goal_length:
        update = remaining <= 0
        if self.goal_reach:
          # Reached-or-cap on replay states: same rule as the env and
          # imagination. t = 0 always switches (remaining starts at 0).
          held = sg(self._goal_from_skill(jax.tree.map(sg, mgr_skill), bdims=1))
          update = jnp.logical_or(
              update, jnp.logical_and(self._goal_reached(
                  held, feat, skill=mgr_skill), t > 0))
      else:
        update = jnp.equal(t % K, 0)
      emit = self._emit_manager(
          self._mgr_input(feat, mgr_skill), 1, deterministic=deterministic,
          prev_mgr_skill=mgr_skill)
      mgr_skill = self._advance_mgr_skill(mgr_skill, emit, update)
      if self.variable_goal_length:
        p = self._duration_steps(mgr_skill)
        cd_steps = jnp.where(update, p, remaining)
        remaining = cd_steps - 1
      else:
        cd_steps = jnp.broadcast_to(K - (t % K), remaining.shape)
      # ``countdown`` is output-only (steps left incl. current); it must never
      # enter the carry skill dict, which other code tree-maps over.
      out = {**mgr_skill, 'countdown': i32(cd_steps)}
      if self.goal_smdp:
        # Output-only, like ``countdown``: with reach-based switches the mask
        # cannot be rebuilt from durations (``_switch_mask_from_skills``).
        out['switch'] = jnp.broadcast_to(f32(update), remaining.shape)
      return (mgr_skill, remaining), out

    if T <= 1:
      _, skill = body((mgr_skill, init_remaining), 0)
      skills = jax.tree.map(lambda x: x[:, None], skill)
    else:
      _, skills = nj.scan(
          body, (mgr_skill, init_remaining), jnp.arange(T), axis=0)

      def orient_time(s):
        if s.shape[0] == B and s.shape[1] == T:
          return s
        if s.shape[0] == T and s.shape[1] == B:
          return jnp.swapaxes(s, 0, 1)
        return s

      skills = jax.tree.map(orient_time, skills)

    if downsample:
      # Only keep the skills at every K'th timestep (t where t % K == 0)
      skills = jax.tree.map(lambda s: s[:, ::K], skills)
    return skills

  def _switch_mask_from_skills(self, skills):
    """Decision mask ``(B, T)`` consistent with a ``_manager_skills_on_sequence`` trace."""
    T = skills['skill'].shape[1]
    B = skills['skill'].shape[0]
    if 'switch' in skills:
      # Reached-or-cap: the scan recorded its own decisions.
      return f32(skills['switch'])
    if self.variable_goal_length:
      p = self._duration_steps(skills)  # (B, T); honors goal_duration_fixed

      def body(remaining, pt):
        update = remaining <= 0
        remaining = jnp.where(update, pt, remaining) - 1
        return remaining, f32(update)

      init = jnp.zeros((B,), i32)
      if T <= 1:
        _, switch = body(init, p[:, 0])
        return switch[:, None]
      _, switches = jax.lax.scan(body, init, jnp.swapaxes(p, 0, 1))
      return jnp.swapaxes(switches, 0, 1)

    K = max(1, int(self.manager_sample_freq))
    pos = jnp.arange(T)
    return jnp.broadcast_to(f32(jnp.equal(pos % K, 0)), (B, T))
