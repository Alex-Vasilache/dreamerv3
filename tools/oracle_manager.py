"""Oracle-manager diagnostic for pin pad: is the manager or the worker the bottleneck?

Loads a trained HRL checkpoint, throws its manager away and replaces it with a
scripted oracle that always asks for the NEXT pad of the target sequence, then
lets the trained worker chase that goal in the real environment. If the worker
then completes the sequence, the run failed because of the manager.

Pipeline per checkpoint (all in the real PinPad env, 2000-step episodes):

1. Collect real posterior states (``deter``) together with the env internals
   (player tile, sequence progress) from three behaviour policies, with the
   agent's own encoder+RSSM filtering every step:
     own     -- the checkpoint's own manager+worker (this is also the CONTROL),
     random  -- uniform random actions,
     script  -- a scripted expert that walks to the pads in the right order
                (eps=0.2 random moves). Only used to SEE states with every level
                of sequence progress; it never acts in the oracle test.
2. Goal for pad k = goal_dec(mode(goal_enc(deter))) of states on pad k -- a
   decoded code the manager could have emitted. Variants:
     mode       -- most frequent code over all states standing on pad k,
     mode2/3    -- 2nd/3rd most frequent code (sensitivity),
     progress   -- most frequent code over states on pad k whose sequence
                   progress is exactly k+1 (the prefix target[:k+1] has just
                   been entered, so the history bar in the image matches).
3. Oracle loop: next pad = target[p] where p is the env's current correct
   prefix length (longest suffix of the pressed-pad deque that is a prefix of
   the target). The goal for that pad is held until the pad is pressed (the
   env progress changes); a reach-test firing without the press re-issues the
   same goal, so it is a no-op. The worker never sees the countdown
   (worker_timed_goals is off in the recipe), so the hold cap is irrelevant.

Reported per checkpoint and arm: return mean, completions, max correct prefix
per episode, correct presses per episode, and the reach rate (own manager:
fraction of holds ended by the reach test rather than the cap; oracle:
fraction of goal segments in which the reach test fired at least once).

Usage:
  python tools/oracle_manager.py --runs h0875 h0881 --episodes 10 \
      --out /work/DoyaU/vasilache/work/oracle_manager/results.json
"""
import argparse
import collections
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
  sys.path.insert(0, _REPO)

BUCKET = '/bucket/DoyaU/vasilache/bucket/results/dreamerv3'


def find_run(name):
  if os.path.isdir(name):
    return name
  hits = sorted(glob.glob(os.path.join(BUCKET, f'{name}_*')))
  assert len(hits) == 1, (name, hits)
  return hits[0]


def ckpt_file(run, step):
  ms = os.path.join(run, 'logdir', 'ckpt_milestones')
  if step == 'latest':
    ck = os.path.join(run, 'logdir', 'ckpt')
    return os.path.join(ck, open(os.path.join(ck, 'latest')).read().strip(),
                        'agent.pkl')
  if step == 'last':
    step = sorted(os.listdir(ms))[-1]
  return os.path.join(ms, f'{int(step):012d}', 'agent.pkl')


# --------------------------------------------------------------------------
# Environment helpers (read PinPad internals directly).

def correct_prefix(seq, target):
  """Length of the longest suffix of ``seq`` that is a prefix of ``target``."""
  seq = tuple(seq)
  for n in range(min(len(seq), len(target)), 0, -1):
    if seq[-n:] == tuple(target[:n]):
      return n
  return 0


class Envs:
  """B independent PinPad envs stepped in lockstep."""

  def __init__(self, task, batch, length, seed):
    from embodied.envs.pinpad import PinPad
    self.envs = []
    for i in range(batch):
      e = PinPad(task, length=length)
      e.random = np.random.RandomState(seed * 1000 + i)
      self.envs.append(e)
    e = self.envs[0]
    self.target = e.target
    self.layout = e.layout
    self.pad_tiles = {p: np.argwhere(e.layout == p) for p in self.target}
    self.dist = {p: self._bfs(p) for p in self.target}

  MOVES = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]

  def _bfs(self, pad):
    """Steps to the nearest tile of ``pad`` without crossing any other pad."""
    lay = self.layout
    free = (lay != '#') & ((lay == pad) | ~np.isin(lay, list(self.target)))
    dist = np.full(lay.shape, np.inf)
    queue = collections.deque()
    for x, y in self.pad_tiles[pad]:
      dist[x, y] = 0
      queue.append((x, y))
    while queue:
      x, y = queue.popleft()
      for dx, dy in self.MOVES[1:]:
        u, v = x + dx, y + dy
        if (0 <= u < lay.shape[0] and 0 <= v < lay.shape[1] and free[u, v]
            and dist[u, v] == np.inf):
          dist[u, v] = dist[x, y] + 1
          queue.append((u, v))
    return dist

  def _greedy(self, pos, pad):
    """(action, next position) one step along the pad-avoiding shortest path."""
    dist = self.dist[pad]
    if dist[pos] == 0:
      return 0, pos
    best = (np.inf, 0, pos)
    for a, (dx, dy) in enumerate(self.MOVES[1:], 1):
      u = int(np.clip(pos[0] + dx, 0, 15))
      v = int(np.clip(pos[1] + dy, 0, 13))
      if dist[u, v] < best[0]:
        best = (dist[u, v], a, (u, v))
    return best[1], best[2]

  def waypoint(self, i, H):
    """Tile H steps ahead on the shortest pad-avoiding path to the next pad,
    whether that tile is the pad itself, and the progress label it implies."""
    e = self.envs[i]
    p = correct_prefix(e.sequence, self.target)
    pad = self.target[p % len(self.target)]
    pos = tuple(int(c) for c in e.player)
    for _ in range(H):
      if self.dist[pad][pos] == 0:
        break
      _, pos = self._greedy(pos, pad)
    on_pad = self.dist[pad][pos] == 0
    return pos, on_pad, (p % len(self.target) + 1) if on_pad else p

  def step(self, actions, reset):
    obs = [e.step({'action': int(a), 'reset': reset}) for e, a in
           zip(self.envs, actions)]
    stack = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
    return stack

  def info(self):
    tiles = [e.layout[e.player[0]][e.player[1]] for e in self.envs]
    prog = [correct_prefix(e.sequence, self.target) for e in self.envs]
    last = [e.sequence[-1] if e.sequence else '' for e in self.envs]
    return tiles, np.array(prog), last, [e.player for e in self.envs]

  def expert_action(self, i, rng, eps=0.2):
    """Shortest pad-avoiding step toward the next pad; eps random moves."""
    e = self.envs[i]
    if rng.rand() < eps:
      return rng.randint(5)
    p = correct_prefix(e.sequence, self.target)
    pad = self.target[p % len(self.target)]
    return self._greedy(tuple(int(c) for c in e.player), pad)[0]


# --------------------------------------------------------------------------
# Agent wrapper.

class Oracle:

  def __init__(self, run, step, platform, compute_dtype, batch):
    os.environ.setdefault('JAX_PLATFORMS', platform)
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from embodied.jax import internal
    from embodied.jax.agent import Options
    from dreamerv3.agent import Agent as AgentCls

    self.jax, self.jnp, self.nj = jax, jnp, nj
    config = elements.Config.load(os.path.join(run, 'logdir', 'config.yaml'))
    self.config = config
    setup = {k: v for k, v in config.jax.items()
             if k not in Options.__dataclass_fields__}
    setup.update(platform=platform, prealloc=False, transfer_guard=False)
    if compute_dtype:
      setup.update(compute_dtype=compute_dtype)
    internal.setup(**setup)

    import elements as el
    obs_space = {
        'image': el.Space(np.uint8, (64, 64, 3)),
        'reward': el.Space(np.float32),
        'is_first': el.Space(bool),
        'is_last': el.Space(bool),
        'is_terminal': el.Space(bool),
    }
    act_space = {'action': el.Space(np.int32, (), 0, 5)}
    agent_cfg = el.Config(
        **config.agent, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=config.replica, replicas=config.replicas,
        train_ratio=config.run.train_ratio, replay_size=config.replay.size)
    model = object.__new__(AgentCls)
    model.__init__(obs_space, act_space, agent_cfg)
    self.model = model
    assert model.use_hrl
    assert model.worker_goal_input == 'decoded', model.worker_goal_input
    assert not model.worker_timed_goals
    assert not getattr(model, 'mgr_attn_groups', 0)
    assert not getattr(model, 'mgr_instr', 0)
    assert not getattr(model, 'goal_mask_groups', 0)
    assert model.goal_reach, 'recipe expects the reach test'

    with open(ckpt_file(run, step), 'rb') as f:
      saved = pickle.load(f)['params']
    self.state = jax.device_put({k: np.asarray(v) for k, v in saved.items()})
    self.B = batch
    sg = jax.lax.stop_gradient
    sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
    kw = dict(training=False, single=True)
    f32 = jnp.float32

    def observe(carry, obs):
      enc_c, dyn_c, dec_c, prevact, mgr_skill, mgr_step = carry
      reset = obs['is_first']
      enc_c, _, tokens = model.enc(enc_c, obs, reset, **kw)
      dyn_c, _, feat = model.dyn.observe(dyn_c, tokens, prevact, reset, **kw)
      return (enc_c, dyn_c, dec_c, prevact, mgr_skill, mgr_step), feat, reset

    def cos_of(goal, feat):
      from dreamerv3.hrl.tensors import goal_reward_cosine_max
      return goal_reward_cosine_max(f32(goal), f32(model.feat2deter(feat)))

    def own_step(carry, obs):
      carry, feat, reset = observe(carry, obs)
      enc_c, dyn_c, dec_c, prevact, mgr_skill, mgr_step = carry
      prev_goal = mgr_skill['goal_deter']
      # Reach test of the goal held so far (what _manager_skill_step uses).
      reached = model._goal_reached(prev_goal, feat, skill=mgr_skill)
      mgr_skill, goal, mgr_step, refresh = model._manager_skill_step(
          feat, mgr_skill, mgr_step, reset)
      pol = model.pol(model._feat_goal2tensor(
          feat, model._wkr_goal_in(goal, mgr_skill)), bdims=1)
      act = sample(pol)
      carry = (enc_c, dyn_c, dec_c, act, mgr_skill, mgr_step)
      return carry, act, dict(
          deter=f32(feat['deter']), reached=reached, refresh=refresh,
          cos=cos_of(prev_goal, feat))

    def oracle_step(carry, obs, goal, held):
      # ``held``: the goal in force on the previous step. The reach test is
      # asked about it (as in _manager_skill_step), BEFORE the oracle swaps in
      # the goal for the next pad -- otherwise arriving on the pad switches the
      # goal first and the reach test never sees the on-pad state.
      carry, feat, reset = observe(carry, obs)
      enc_c, dyn_c, dec_c, prevact, mgr_skill, mgr_step = carry
      goal = sg(goal.astype(f32))
      reached = model._goal_reached(sg(held.astype(f32)), feat, skill=None)
      pol = model.pol(model._feat_goal2tensor(feat, goal), bdims=1)
      act = sample(pol)
      carry = (enc_c, dyn_c, dec_c, act, mgr_skill, mgr_step)
      return carry, act, dict(deter=f32(feat['deter']), reached=reached,
                              cos=cos_of(goal, feat))

    def watch_step(carry, obs, act):
      # Filter only: the behaviour policy acts outside (random / scripted).
      carry, feat, reset = observe(carry, obs)
      enc_c, dyn_c, dec_c, prevact, mgr_skill, mgr_step = carry
      carry = (enc_c, dyn_c, dec_c, act, mgr_skill, mgr_step)
      return carry, dict(deter=f32(feat['deter']))

    def encdec(deter):
      enc = model.goal_enc(sg(f32(deter)), 1)
      dist = enc['skill'] if isinstance(enc, dict) else enc
      C = int(model.skill_shape[-1])
      ids = jnp.argmax(dist.pred(), -1)
      return ids

    def decode(ids):
      C = int(model.skill_shape[-1])
      code = jax.nn.one_hot(ids, C, dtype=f32)
      return f32(model.goal_dec(code, 1).pred())

    def init(dummy):
      return model.init_policy(self.B)

    def jitp(fn):
      p = nj.pure(fn)
      return jax.jit(lambda st, seed, *a: p(st, *a, seed=seed)[1])

    self._own = jitp(own_step)
    self._oracle = jitp(oracle_step)
    self._watch = jitp(watch_step)
    self._encdec = jitp(encdec)
    self._decode = jitp(decode)
    self._init = jitp(init)
    self.target = None
    self.seed = 0

  def _seed(self):
    self.seed += 1
    return self.jnp.array([self.seed, 0], self.jnp.uint32)

  def init(self):
    return self._init(self.state, self._seed(), self.jnp.zeros(()))

  def own(self, carry, obs):
    return self._own(self.state, self._seed(), carry, obs)

  def oracle(self, carry, obs, goal, held):
    return self._oracle(self.state, self._seed(), carry, obs, goal, held)

  def watch(self, carry, obs, act):
    return self._watch(self.state, self._seed(), carry, obs,
                       {'action': self.jnp.asarray(act, self.jnp.int32)})

  def codes(self, deters, chunk=1024):
    out = []
    for i in range(0, len(deters), chunk):
      out.append(np.asarray(self._encdec(
          self.state, self._seed(), self.jnp.asarray(deters[i:i + chunk]))))
    return np.concatenate(out)

  def decode(self, ids):
    return np.asarray(self._decode(self.state, self._seed(),
                                   self.jnp.asarray(np.asarray(ids))))


# --------------------------------------------------------------------------
# Rollouts.

def agent_obs(obs):
  return {k: obs[k] for k in ('image', 'reward', 'is_first', 'is_last',
                              'is_terminal')}


def rollout(agent, task, mode, episodes, batch, length, seed, goals=None,
            record=False, log=print, library=None, horizon=8, cap=8):
  """Run ``episodes`` episodes (in groups of ``batch``) and return stats.

  mode: 'own' | 'oracle' | 'waypoint' | 'random' | 'script'. With ``record``
  also returns (deter, tile, progress, position) of every step for goal
  construction. 'waypoint' takes ``library`` (see ``WaypointLibrary``) and
  re-plans when the reach test fires, the hold reaches ``cap`` or the
  progress changes."""
  stats = collections.defaultdict(list)
  rec = dict(deter=[], tile=[], prog=[], pos=[])
  rng = np.random.RandomState(seed + 7)
  for g0 in range(0, episodes, batch):
    envs = Envs(task, batch, length, seed + g0)
    target = envs.target
    carry = agent.init()
    obs = envs.step(np.zeros(batch, int), True)
    ret = np.zeros(batch)
    maxprog = np.zeros(batch, int)
    presses = np.zeros(batch, int)
    holds = np.zeros(batch)
    reach_holds = np.zeros(batch)
    seg_n = np.zeros(batch)
    seg_reached = np.zeros(batch)
    seg_pressed = np.zeros(batch)
    cur_reached = np.zeros(batch, bool)
    held_idx = np.zeros(batch, int)
    npad = len(target)
    pad_seg = np.zeros(npad)       # goal segments per target pad
    pad_press = np.zeros(npad)     # ... that ended with that pad pressed
    pad_reach = np.zeros(npad)     # ... in which the reach test fired
    pad_endby = np.zeros((npad, npad + 1))  # last pad pressed when it ended
    tiles, prog, last, pos = envs.info()
    prev_prog = prog.copy()
    wp_goal = None
    wp_hold = np.zeros(batch, int)
    wp_fallback = 0
    wp_plans = 0
    t0 = time.time()
    for t in range(length + 1):
      o = agent_obs(obs)
      carry_prev = carry
      if mode == 'own':
        carry, act, out = agent.own(carry, o)
        refresh = np.asarray(out['refresh'])
        reached = np.asarray(out['reached'])
        if t > 0:
          holds += refresh
          reach_holds += refresh & reached
      elif mode == 'oracle':
        nxt = prog % npad
        if t == 0:
          held_idx = nxt.copy()
        carry, act, out = agent.oracle(carry, o, goals[nxt], goals[held_idx])
        reached = np.asarray(out['reached'])
        if t > 0:
          cur_reached |= reached
          # Segment of goal ``held_idx`` ends when the oracle's next pad
          # changes (pressed, or progress lost on a wrong pad / teleport).
          end = nxt != held_idx
          pressed = end & (np.array([l == target[i] for l, i in
                                     zip(last, held_idx)]))
          seg_n += end
          seg_reached += end & cur_reached
          seg_pressed += pressed
          for i in np.where(end)[0]:
            pad_seg[held_idx[i]] += 1
            pad_press[held_idx[i]] += pressed[i]
            pad_reach[held_idx[i]] += cur_reached[i]
            pad_endby[held_idx[i], target.index(last[i]) if last[i] in target
                      else npad] += 1
          cur_reached = np.where(end, False, cur_reached)
          held_idx = np.where(end, nxt, held_idx)
      elif mode == 'waypoint':
        if wp_goal is None:
          wp_goal = np.zeros((batch, library.dim), np.float32)
          replan = np.ones(batch, bool)
        carry, act, out = agent.oracle(carry, o, wp_goal, wp_goal)
        reached = np.asarray(out['reached'])
        if t > 0:
          replan = reached | (wp_hold >= cap) | (prog != held_prog)
          holds += replan
          reach_holds += replan & reached
        if replan.any():
          new = wp_goal.copy()
          for i in np.where(replan)[0]:
            wpos, _, wprog = envs.waypoint(i, horizon)
            new[i], fb = library.goal(wpos, wprog)
            wp_fallback += fb
            wp_plans += 1
          wp_hold = np.where(replan, 0, wp_hold)
          # Act on the new goal at this same step, as the agent does.
          carry, act, out = agent.oracle(carry_prev, o, new, wp_goal)
          wp_goal = new
        wp_hold += 1
        held_prog = prog.copy()
      else:
        if mode == 'random':
          a = rng.randint(5, size=batch)
        else:
          a = np.array([envs.expert_action(i, rng) for i in range(batch)])
        carry, out = agent.watch(carry, o, a)
        act = {'action': a}
      if record:
        rec['deter'].append(np.asarray(out['deter']))
        rec['tile'].append(np.array(tiles))
        rec['prog'].append(prog.copy())
        rec['pos'].append(np.array(pos))
      if t == length:
        break
      a = np.asarray(act['action']).reshape(batch)
      obs = envs.step(a, False)
      ret += obs['reward']
      tiles, prog, last, pos = envs.info()
      # A correct press: progress went up by one (or restarted at 1 with the
      # first pad).
      inc = (prog != prev_prog) & ((prog == prev_prog + 1) | (prog == 1))
      presses += inc
      maxprog = np.maximum(maxprog, prog)
      prev_prog = prog.copy()
    stats['return'] += ret.tolist()
    stats['maxprog'] += maxprog.tolist()
    stats['presses'] += presses.tolist()
    stats['length'] += [length] * batch
    if mode == 'waypoint':
      stats['wp_fallback'].append(wp_fallback)
      stats['wp_plans'].append(wp_plans)
    if mode in ('own', 'waypoint'):
      stats['holds'] += holds.tolist()
      stats['reach_holds'] += reach_holds.tolist()
    if mode == 'oracle':
      stats['segments'] += seg_n.tolist()
      stats['seg_reached'] += seg_reached.tolist()
      stats['seg_pressed'] += seg_pressed.tolist()
      stats['open_reached'] += cur_reached.tolist()
      stats['pad_seg'].append(pad_seg)
      stats['pad_press'].append(pad_press)
      stats['pad_reach'].append(pad_reach)
      stats['pad_endby'].append(pad_endby)
    log(f'    {mode} eps {g0}-{g0 + batch - 1}: return {ret.mean():.1f} '
        f'maxprog {maxprog.mean():.2f} ({time.time() - t0:.0f}s)')
  if record:
    rec = {k: np.concatenate(v) if k == 'deter' else np.concatenate(v)
           for k, v in rec.items()}
  return dict(stats), (rec if record else None)


def summarize(mode, s):
  out = {
      'return_mean': float(np.mean(s['return'])),
      'return_std': float(np.std(s['return'])),
      'completions_mean': float(np.mean(s['return']) / 10.0),
      'maxprog_mean': float(np.mean(s['maxprog'])),
      'maxprog_max': int(np.max(s['maxprog'])),
      'presses_mean': float(np.mean(s['presses'])),
      'episodes': len(s['return']),
  }
  if mode == 'waypoint':
    out['lookup_fallback_frac'] = float(
        np.sum(s['wp_fallback']) / max(1, np.sum(s['wp_plans'])))
  if mode in ('own', 'waypoint'):
    out['reach_rate'] = float(np.sum(s['reach_holds']) / max(1, np.sum(s['holds'])))
    out['hold_len'] = float(s['length'][0] * len(s['holds']) / max(1, np.sum(s['holds'])))
  if mode == 'oracle':
    # Segments = goal periods that ended with a progress change; the open
    # last segment of each episode counts too.
    n = np.sum(s['segments']) + len(s['return'])
    r = np.sum(s['seg_reached']) + np.sum(s['open_reached'])
    out['reach_rate'] = float(r / max(1, n))
    out['press_rate'] = float(np.sum(s['seg_pressed']) / max(1, n))
    seg = np.sum(s['pad_seg'], 0)
    out['pad_segments'] = seg.astype(int).tolist()
    out['pad_press_rate'] = np.round(
        np.sum(s['pad_press'], 0) / np.maximum(seg, 1), 3).tolist()
    out['pad_end_by'] = np.sum(s['pad_endby'], 0).astype(int).tolist()
    out['pad_reach_rate'] = np.round(
        np.sum(s['pad_reach'], 0) / np.maximum(seg, 1), 3).tolist()
  return out


class WaypointLibrary:
  """Decoded goal per (tile, progress): the most frequent goal code of the
  recorded real states at that tile with that sequence progress, falling back
  to the tile alone (any progress), then to the nearest recorded tile."""

  def __init__(self, agent, rec, ids):
    key = lambda row: tuple(int(x) for x in row)
    full = collections.defaultdict(collections.Counter)
    tile = collections.defaultdict(collections.Counter)
    for (x, y), p, code in zip(rec['pos'], rec['prog'], ids):
      c = key(code)
      full[(int(x), int(y), int(p))][c] += 1
      tile[(int(x), int(y))][c] += 1
    codes = {}
    for k, cnt in list(full.items()) + list(tile.items()):
      codes[k] = cnt.most_common(1)[0][0]
    keys = list(codes)
    vecs = agent.decode(np.array([codes[k] for k in keys]))
    self.vec = dict(zip(keys, vecs))
    self.tiles = np.array([k for k in keys if len(k) == 2])
    self.dim = vecs.shape[-1]

  def goal(self, pos, prog):
    """(goal vector, 0 = exact (tile, progress) hit / 1 = fallback)."""
    k = (int(pos[0]), int(pos[1]), int(prog))
    if k in self.vec:
      return self.vec[k], 0
    if k[:2] in self.vec:
      return self.vec[k[:2]], 1
    near = self.tiles[np.abs(self.tiles - np.array(pos)).sum(1).argmin()]
    return self.vec[tuple(int(c) for c in near)], 1


def build_goals(agent, rec, target, log=print, ids=None):
  """Goal vectors (len(target), D) per variant from recorded states."""
  ids = agent.codes(rec['deter']) if ids is None else ids
  key = lambda row: tuple(int(x) for x in row)
  variants = {}
  info = {}
  for name in ('mode', 'mode2', 'mode3', 'progress'):
    chosen = []
    meta = []
    for k, pad in enumerate(target):
      on = rec['tile'] == pad
      if name == 'progress':
        sel = on & (rec['prog'] == k + 1)
        rank = 0
        if sel.sum() == 0:
          sel, tag = on, 'fallback_mode'
        else:
          tag = 'ok'
      else:
        sel, rank, tag = on, {'mode': 0, 'mode2': 1, 'mode3': 2}[name], 'ok'
      cnt = collections.Counter(key(r) for r in ids[sel])
      top = cnt.most_common(rank + 1)
      if len(top) <= rank:
        top, tag = cnt.most_common(1), 'fallback_top1'
        rank = 0
      code, n = top[rank]
      chosen.append(code)
      meta.append(dict(pad=pad, states=int(sel.sum()), code=list(code),
                       code_count=int(n), distinct_codes=len(cnt), note=tag))
    variants[name] = agent.decode(np.array(chosen))
    info[name] = meta
    # cos_max(goal_k, deter) averaged over states standing on pad j: does
    # goal k actually point at pad k? (rows goal, cols pad)
    g = variants[name]
    mat = np.zeros((len(target), len(target)))
    for j, padj in enumerate(target):
      d = rec['deter'][rec['tile'] == padj]
      d = d[np.random.RandomState(0).permutation(len(d))[:500]]
      norm = np.maximum(np.linalg.norm(g, axis=-1)[:, None],
                        np.linalg.norm(d, axis=-1)[None, :])
      mat[:, j] = ((g @ d.T) / norm ** 2).mean(1)
    info[name + '_cos'] = np.round(mat, 3).tolist()
    log(f'    cos[{name}] diag ' + ' '.join(f'{mat[k, k]:.2f}' for k in range(len(target)))
        + ' | best-pad ' + ''.join(target[i] for i in mat.argmax(1)))
    log(f'    goals[{name}]: ' + ', '.join(
        f"{m['pad']}:{m['code_count']}/{m['states']}{'' if m['note'] == 'ok' else '*'}"
        for m in meta))
  return variants, info


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--runs', nargs='+', required=True)
  ap.add_argument('--step', default='last')
  ap.add_argument('--episodes', type=int, default=10)
  ap.add_argument('--collect_episodes', type=int, default=10)
  ap.add_argument('--batch', type=int, default=10)
  ap.add_argument('--length', type=int, default=2000)
  ap.add_argument('--variants', nargs='+',
                  default=['mode', 'mode2', 'mode3', 'progress'])
  ap.add_argument('--horizons', nargs='+', type=int, default=[4, 8],
                  help='waypoint oracle look-ahead (steps); empty = skip')
  ap.add_argument('--platform', default='cpu')
  ap.add_argument('--compute_dtype', default='')
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.environ.pop('DREAMERV3_CONV_IMPL', None) if args.platform == 'cpu' else None
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  results = {}
  if os.path.exists(args.out):
    results = json.load(open(args.out))
  log = lambda m: print(m, flush=True)
  dtype = args.compute_dtype or ('float32' if args.platform == 'cpu' else '')
  for name in args.runs:
    run = find_run(name)
    tag = os.path.basename(run).split('_')[0]
    if tag in results and results[tag].get('done'):
      log(f'{tag}: done already, skipping')
      continue
    task = None
    log(f'== {tag} ({run})')
    t0 = time.time()
    agent = Oracle(run, args.step, args.platform, dtype, args.batch)
    task = agent.config.task.split('_', 1)[1]
    length = args.length
    res = dict(run=run, ckpt=ckpt_file(run, args.step), task=task)
    s_own, rec_own = rollout(agent, task, 'own', args.episodes, args.batch,
                             length, args.seed, record=True, log=log)
    res['own'] = summarize('own', s_own)
    log(f'  own: {res["own"]}')
    recs = [rec_own]
    for mode in ('random', 'script'):
      _, r = rollout(agent, task, mode, args.collect_episodes, args.batch,
                     length, args.seed + 100, record=True, log=log)
      recs.append(r)
    rec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    target = Envs(task, 1, length, 0).target
    ids = agent.codes(rec['deter'])
    goals, ginfo = build_goals(agent, rec, target, log=log, ids=ids)
    res['goal_info'] = ginfo
    library = WaypointLibrary(agent, rec, ids)
    cap = int(agent.config.agent.goal_duration_fixed) or 8
    for H in args.horizons:
      s, _ = rollout(agent, task, 'waypoint', args.episodes, args.batch,
                     length, args.seed, library=library, horizon=H, cap=cap,
                     log=log)
      res[f'waypoint_H{H}'] = summarize('waypoint', s)
      log(f'  waypoint_H{H}: {res[f"waypoint_H{H}"]}')
    for v in args.variants:
      s, _ = rollout(agent, task, 'oracle', args.episodes, args.batch, length,
                     args.seed, goals=goals[v], log=log)
      res[f'oracle_{v}'] = summarize('oracle', s)
      log(f'  oracle_{v}: {res[f"oracle_{v}"]}')
    res['seconds'] = time.time() - t0
    res['done'] = True
    results[tag] = res
    json.dump(results, open(args.out, 'w'), indent=1)
  print_table(results, args.variants)


def print_table(results, variants=None):
  print('run   arm              return  maxprog  presses  reach')
  for tag, r in results.items():
    for arm in [k for k in r if k == 'own' or k.startswith(('oracle_', 'waypoint_'))]:
      a = r[arm]
      print(f"{tag} {arm:16s} {a['return_mean']:7.1f} {a['maxprog_mean']:7.2f} "
            f"{a['presses_mean']:8.1f} {a['reach_rate']:6.2f}")


if __name__ == '__main__':
  main()
