"""Does the trained world model predict the sparse pin pad reward?

Loads a recipe checkpoint with ``tools/oracle_manager.Oracle`` and runs B real
PinPad envs. Every observation is filtered through the checkpoint's encoder +
RSSM posterior (same path as training/acting). At every step we read

  rew_post   reward head on the posterior feat (the rewarding frame is SEEN:
             the env paints the background green on that frame),
  rew_prior  reward head on the 1-step prior (imagine from post_{t-1} with
             a_{t-1}; the rewarding frame is not seen),
  rew_ol     reward head after K open-loop imagined steps from post_{t-K}
             with the true actions (only computed at events),
  val        manager extrinsic critic ``mgr_extr_val`` on the posterior,
             denormalised with ``mgr_extr_valnorm``.

Behaviour policies (``--modes``):
  own              the checkpoint's own manager+worker (in-distribution),
  script<eps>      scripted expert, shortest pad-avoiding BFS path to the next
                   pad of the TRUE order, eps-random moves (script0 = exact),
  swap<eps>        same, order 1-2-3-5-4-6 (ends on pad 6, never rewarded),
  reverse<eps>     same, order 5-4-3-2-1-6.
  <mode>+<pad>     visit <pad> first in every cycle (e.g. script0+3 walks
                   3-1-2-3-4-5-6), so the pressed-pad history bar is already
                   full (6 entries) when the sequence is completed -- like the
                   agent's own completions, which dither 1-3-1 at the start.
For wrong orders the event is the step the pressed-pad deque becomes the full
wrong sequence (i.e. pad 6 entered as the 6th pad).

Usage:
  python tools/reward_head_probe.py --runs h0884 h0884@2000000 h0887 \
      --out /path/results.json
"""
import argparse
import json
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for p in (_REPO, _HERE):
  if p not in sys.path:
    sys.path.insert(0, p)

import oracle_manager as om  # noqa: E402


class Probe:

  def __init__(self, oracle, K):
    jax, jnp, nj = oracle.jax, oracle.jnp, oracle.nj
    model = oracle.model
    self.o, self.jnp, self.K = oracle, jnp, K
    f32 = jnp.float32
    kw = dict(training=False, single=True)

    def rew_of(feat):
      return f32(model.rew(model.feat2tensor(feat), 1).pred())

    def post(dyn_c):
      inp = model.feat2tensor(dyn_c)
      off, scale = model.mgr_extr_valnorm.stats()
      val = f32(model.mgr_extr_val(inp, 1).pred()) * scale + off
      return dict(rew=rew_of(dyn_c), val=val)

    def prior(dyn_c, act):
      _, (feat, _) = model.dyn.imagine(dyn_c, act, 1, **kw)
      return rew_of(feat)

    def openloop(dyn_c, acts):
      for k in range(K):
        dyn_c, (feat, _) = model.dyn.imagine(
            dyn_c, {'action': acts[k]}, 1, **kw)
      return rew_of(feat)

    def jitp(fn):
      p = nj.pure(fn)
      return jax.jit(lambda st, seed, *a: p(st, *a, seed=seed)[1])

    self._post, self._prior, self._ol = jitp(post), jitp(prior), jitp(openloop)

  def rollout(self, task, mode, length, seed):
    """Returns per-event records (true rewards, wrong-order completions)."""
    o, jnp, K = self.o, self.jnp, self.K
    m = re.fullmatch(r'(own|script|swap|reverse)([0-9.]*)(?:\+(\w))?', mode)
    kind, eps, prefix = m.group(1), float(m.group(2) or 0), m.group(3)
    B = o.B
    envs = om.Envs(task, B, 2000, seed)
    tgt = list(envs.target)
    order = dict(script=tgt, own=tgt,
                 swap=tgt[:3] + [tgt[4], tgt[3], tgt[5]],
                 reverse=tgt[4::-1] + [tgt[5]])[kind]
    full = list(order)  # the sequence whose completion is the event
    if prefix:
      order = [prefix] + order
    rng = np.random.RandomState(seed + 7)
    nxt = np.zeros(B, int)       # index into ``order`` the script heads for
    carry = o.init()
    obs = envs.step(np.zeros(B, int), True)
    prev_act = np.zeros(B, int)
    hist_dyn, hist_act = [], []
    rew, rpost, rprior, val = [], [], [], []
    ev_true, ev_wrong = [], []
    prev_seq = [tuple(e.sequence) for e in envs.envs]
    for t in range(length):
      dyn_prev = carry[1]
      if kind == 'own':
        carry, act, _ = o.own(carry, om.agent_obs(obs))
        a = np.asarray(act['action'])
      else:
        a = np.zeros(B, int)
        for i, e in enumerate(envs.envs):
          pos = tuple(int(c) for c in e.player)
          if e.layout[pos] == order[nxt[i]]:
            nxt[i] = (nxt[i] + 1) % len(order)
          if rng.rand() < eps:
            a[i] = rng.randint(5)
          else:
            a[i] = envs._greedy(pos, order[nxt[i]])[0]
        carry, _ = o.watch(carry, om.agent_obs(obs), a)
      dyn = carry[1]
      out = self._post(o.state, o._seed(), dyn)
      pr = self._prior(o.state, o._seed(), dyn_prev,
                       {'action': jnp.asarray(prev_act, jnp.int32)})
      pr = np.where(obs['is_first'], np.nan, np.asarray(pr))
      rew.append(obs['reward'])
      rpost.append(np.asarray(out['rew']))
      rprior.append(pr)
      val.append(np.asarray(out['val']))
      hist_dyn.append(dyn)
      hist_act.append(prev_act)   # hist_act[s] = a_{s-1}, led INTO step s
      for i, e in enumerate(envs.envs):
        seq = tuple(e.sequence)
        if obs['reward'][i] > 0:
          ev_true.append((t, i))
        elif (kind in ('swap', 'reverse') and seq == tuple(full)
              and seq != prev_seq[i]):
          ev_wrong.append((t, i))
        prev_seq[i] = seq
      prev_act = a
      obs = envs.step(a, False)
    rew, rpost, rprior, val = map(np.array, (rew, rpost, rprior, val))

    def ol_at(t, i):
      if t < K:
        return float('nan')
      acts = jnp.asarray(np.array(hist_act[t - K + 1:t + 1]), jnp.int32)
      return float(np.asarray(self._ol(o.state, o._seed(), hist_dyn[t - K],
                                       acts))[i])

    def describe(evs):
      return [dict(t=int(t), i=int(i), post=float(rpost[t, i]),
                   prior=float(rprior[t, i]), ol=ol_at(t, i),
                   val_pre=float(val[max(0, t - 4):t, i].mean()) if t else
                   float('nan'))
              for t, i in evs]

    mask = np.ones_like(rew, bool)
    for t, i in ev_true:
      mask[max(0, t - 1):t + 2, i] = False
    return dict(
        true=describe(ev_true), wrong=describe(ev_wrong),
        else_post_max=float(np.where(mask, rpost, -np.inf).max()),
        else_post_fp=int(((rpost > 5) & mask).sum()),
        else_prior_max=float(np.nanmax(np.where(mask, rprior, np.nan))),
        val_median=float(np.median(val)), steps=int(rew.size))


def summarise(r):
  s = dict(steps=r['steps'], else_post_max=round(r['else_post_max'], 3),
           else_post_fp=r['else_post_fp'],
           else_prior_max=round(r['else_prior_max'], 3),
           val_median=round(r['val_median'], 2))
  for kind in ('true', 'wrong'):
    evs = r[kind]
    s[f'{kind}_n'] = len(evs)
    if not evs:
      continue
    for key in ('post', 'prior', 'ol'):
      x = np.array([e[key] for e in evs])
      s[f'{kind}_{key}_mean'] = round(float(np.nanmean(x)), 2)
      s[f'{kind}_{key}_hit'] = int((x > 5).sum())
    s[f'{kind}_val_pre'] = round(
        float(np.nanmean([e['val_pre'] for e in evs])), 2)
  return s


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--runs', nargs='+', required=True,
                  help='run name, optionally name@step (milestone step)')
  ap.add_argument('--task', default='six')
  ap.add_argument('--modes', nargs='+',
                  default=['own', 'script0', 'script0.2', 'swap0.2',
                           'reverse0.2'])
  ap.add_argument('--batch', type=int, default=8)
  ap.add_argument('--length', type=int, default=1000)
  ap.add_argument('--openloop', type=int, default=8)
  ap.add_argument('--platform', default='cpu')
  ap.add_argument('--compute_dtype', default='float32')
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  if args.platform == 'cpu':
    os.environ.pop('DREAMERV3_CONV_IMPL', None)
  results = {}
  for spec in args.runs:
    name, _, step = spec.partition('@')
    oracle = om.Oracle(om.find_run(name), step or 'latest', args.platform,
                       args.compute_dtype, args.batch)
    probe = Probe(oracle, args.openloop)
    results[spec] = {}
    for mode in args.modes:
      r = probe.rollout(args.task, mode, args.length, args.seed)
      s = summarise(r)
      results[spec][mode] = dict(summary=s, events=r)
      print(spec, mode, json.dumps(s), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
      json.dump(results, f)


if __name__ == '__main__':
  main()
