#!/usr/bin/env python3
"""Unattended supervision of the Christmas-break finals (no Claude needed).

Run from cron every 30 min (see docs/FINALS_PLAN.md). Each pass:
 1. resubmits rows that failed (crash, OOM, timeout, node failure, or finished
    short of their step target) into the SAME run dir, so they resume; OOM rows
    get 1.4x memory; after MAX_TRIES the row is given up and logged;
 2. requeues rows that run but have logged nothing for STALE_H hours;
 3. once the manager-horizon test (array 4878530) is over, picks the horizon of
    our agent with the rule below and submits our arrays;
 4. releases the held Maze L/XL arrays of an arm once that arm solves Maze M.
It never deletes anything and never touches jobs that are not in arrays.tsv.

    watch.py            one pass
    watch.py --dry      print what a pass would do, change nothing
"""
import datetime
import fcntl
import glob
import json
import os
import re
import subprocess
import sys

WORK = '/work/DoyaU/vasilache/work'
BUCKET = '/bucket/DoyaU/vasilache/bucket/results/dreamerv3'
STATE = f'{WORK}/finals_watch'
FROZEN = '/apps/unit/DoyaU/vasilache/apps/code/dreamerv3_finals'
MAIN = '/apps/unit/DoyaU/vasilache/apps/code/dreamerv3'
DRY = '--dry' in sys.argv
MAX_TRIES = 3
STALE_H = 3
HZ = '4878530'
HZ_DEADLINE = datetime.datetime(2026, 12, 21, 12, 0)
BAD = ('FAILED', 'OUT_OF_MEMORY', 'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL',
       'DEADLINE', 'PREEMPTED')
PART = {
    'v100': ['-p', 'gpu-v100', '--gres=gpu:v100:1', '-c', '8'],
    'a100': ['-p', 'gpu-a100', '--gres=gpu:a100:1', '-c', '16'],
}
NOW = datetime.datetime.now()


def log(msg):
  line = f'{NOW:%m-%d %H:%M} {msg}'
  print(line)
  if not DRY:
    with open(f'{STATE}/watch.log', 'a') as f:
      f.write(line + '\n')


def sh(cmd, env=None):
  r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     universal_newlines=True, timeout=120,
                     env={**os.environ, **(env or {})})
  if r.returncode:
    raise RuntimeError(f'{" ".join(cmd)}: {r.stderr.strip()[:300]}')
  return r.stdout


def act(cmd, env=None):
  if DRY:
    print('DRY', {k: os.path.basename(v) for k, v in (env or {}).items()},
          ' '.join(cmd))
    return 'DRY'
  return sh(cmd, env).strip()


def load(name, default):
  try:
    with open(f'{STATE}/{name}') as f:
      return json.load(f)
  except FileNotFoundError:
    return default


def save(name, obj):
  if DRY:
    return
  tmp = f'{STATE}/{name}.tmp'
  with open(tmp, 'w') as f:
    json.dump(obj, f, indent=1)
  os.rename(tmp, f'{STATE}/{name}')


def arrays():
  """name -> dict(id, params, mem, part). Tab-separated, '#' comments."""
  out = {}
  with open(f'{STATE}/arrays.tsv') as f:
    for line in f:
      if line.strip() and not line.startswith('#'):
        name, aid, params, mem, part = line.rstrip('\n').split('\t')
        out[name] = dict(id=aid, params=params, mem=int(mem), part=part)
  return out


def register(name, aid, params, mem, part):
  if not DRY:
    with open(f'{STATE}/arrays.tsv', 'a') as f:
      f.write(f'{name}\t{aid}\t{params}\t{mem}\t{part}\n')


def rows(params):
  with open(params) as f:
    return [l.split() for l in f if l.strip()]


def states(jobid):
  """row -> (state, elapsed seconds) for an array. Pending ranges are absent."""
  out = {}
  txt = sh(['sacct', '-j', str(jobid), '-n', '-P', '-X',
            '--format=JobID,State,ElapsedRaw,NodeList,JobIDRaw'])
  for line in txt.splitlines():
    jid, state, el, node, raw = line.split('|')
    m = re.match(r'^\d+_(\d+)$', jid)
    if m:
      out[int(m.group(1))] = (state.split()[0], int(el or 0), node, raw)
  return out


BLACKHOLE_H = 24  # a node that hid its GPU is avoided this long


def blackhole(state, el, raw):
  """A job that died in seconds because the node gave it a GPU it cannot see
  (saion-gpu23 on 12-18 killed 66 rows in 2h this way). Not the row's fault."""
  if state != 'FAILED' or el > 300:
    return False
  for f in glob.glob(f'{WORK}/slurm_logs/*-{raw}.err'):
    with open(f, errors='replace') as fh:
      if 'No visible GPU devices' in fh.read():
        return True
  return False


def bad_nodes():
  d = load('bad_nodes.json', {})
  return sorted(n for n, t in d.items()
                if NOW.timestamp() - t < BLACKHOLE_H * 3600)


def mark_bad(node):
  d = load('bad_nodes.json', {})
  if node and node not in bad_nodes():
    log(f'BAD NODE {node}: GPU not visible; excluded for {BLACKHOLE_H}h')
  d[node] = NOW.timestamp()
  save('bad_nodes.json', d)


def run_dir(row, aid, i):
  _, task, seed, tag = row[:4]
  for root in (WORK, BUCKET):
    d = glob.glob(f'{root}/{tag}_{task}_*_s{seed}_j{aid}_{i}')
    if d:
      return d[0]
  return None


def target(row):
  # Logged steps are env frames: 50M Atari agent steps x action repeat 4.
  return 2e8 if 'dir_atari' in row else 8e6 if 'steps8m' in row else 4e6


def scores(d):
  out = []
  try:
    with open(f'{d}/logdir/scores.jsonl') as f:
      for line in f:
        try:
          r = json.loads(line)
        except ValueError:
          continue  # a line cut by a kill
        if 'episode/score' in r:
          out.append((r['step'], r['episode/score']))
  except (FileNotFoundError, TypeError):
    pass
  return out


def solved(d, goal):
  """Last 10% of the step budget: mean return >= 500 and >= half the episodes
  reach the goal (an ant maze episode scores 0 unless it gets there)."""
  late = [s for step, s in scores(d) if step >= 0.9 * goal]
  if len(late) < 10:
    return False, 0.0
  mean = sum(late) / len(late)
  return mean >= 500 and sum(s > 0 for s in late) >= len(late) / 2, mean


def resubmit(name, a, i, row, state, tries, free=False):
  key = f'{row[3]}'
  t = tries.setdefault(key, dict(n=0, job=None, mem=a['mem']))
  if t.get('gave_up'):
    return
  if t['n'] >= MAX_TRIES and not free:
    t['gave_up'] = True
    log(f'GAVE UP {name} row {i} {row[3]} {row[1]} after {t["n"]} tries ({state})')
    return
  if state == 'OUT_OF_MEMORY':
    t['mem'] = min(int(t['mem'] * 1.4), 300)
  hz = name == 'mhz'
  script = (f'{MAIN}/sbatch/run_benchmark.sbatch' if hz
            else f'{FROZEN}/sbatch/run_finals.sbatch')
  env = dict(PARAMS=a['params'], RUN_ENVS='4', DMC_PROPRIO='False')
  d = run_dir(row, a['id'], i)
  if d and d.startswith(BUCKET):
    return  # archived on purpose
  if d:
    env['RUN_DIR'] = d
  bad = bad_nodes()
  exc = [f'--exclude={",".join(bad)}'] if bad else []
  jid = act(['sbatch', '--parsable', '-J', 'mhz' if hz else f'fin-{name}',
             *PART[a['part']], f'--mem={t["mem"]}G', '-t', '2-00:00:00',
             *exc, f'--array={i}', script], env)
  if not free:
    t['n'] += 1
  t['job'] = jid
  log(f'RESUBMIT {name} row {i} {row[3]} {row[1]} state={state} '
      f'try={t["n"]} mem={t["mem"]}G job={jid}')


def check_array(name, a, tries):
  """Resubmit bad rows; return row -> 'done' | 'live' | 'dead'."""
  st = states(a['id'])
  out = {}
  for i, row in enumerate(rows(a['params'])):
    s, el, node, raw = st.get(i, ('PENDING', 0, '', ''))
    jid = f'{a["id"]}_{i}'
    t = tries.get(row[3])
    if t and t.get('job') and t['job'] != 'DRY':  # a replacement job took over
      s, el, node, raw = states(t['job']).get(i, ('PENDING', 0, '', ''))
      jid = f'{t["job"]}_{i}'
    if t and t.get('gave_up'):
      out[i] = 'dead'
      continue
    if s == 'CANCELLED':  # a person stopped it
      out[i] = 'dead'
      continue
    if s == 'COMPLETED':
      sc = scores(run_dir(row, a['id'], i))
      if sc and sc[-1][0] >= 0.97 * target(row):
        out[i] = 'done'
        continue
      s = 'SHORT'
    if s in BAD or s == 'SHORT':
      if s == 'PREEMPTED' and sh(['squeue', '-h', '-u', os.environ['USER'],
                                  '-r', '-o', '%i']).split().count(jid):
        out[i] = 'live'
        continue
      free = blackhole(s, el, raw)
      if free:
        mark_bad(node)
      resubmit(name, a, i, row, s + (' (no GPU)' if free else ''), tries,
               free)
      out[i] = 'live'
      continue
    out[i] = 'live'
    if s == 'RUNNING' and el > STALE_H * 3600:
      d = run_dir(row, a['id'], i)
      f = f'{d}/logdir/metrics.jsonl'
      age = (NOW.timestamp() - os.path.getmtime(f)) / 3600 if (
          d and os.path.exists(f)) else el / 3600
      if age > STALE_H:
        t = tries.setdefault(row[3], dict(n=0, job=None, mem=a['mem']))
        if t['n'] < MAX_TRIES:
          t['n'] += 1
          act(['scontrol', 'requeue', jid])
          log(f'REQUEUE stale {name} row {i} {row[3]} ({age:.1f}h silent)')
  return out


def decide(hz, status):
  """Pick the manager horizon. Rule fixed on 2026-12-17, before the results:
  800 if it solves at least 3 more of its 8 runs (Maze S + M) than 100 does,
  otherwise 100."""
  over = all(v == 'done' for v in status.values())
  if not over and NOW < HZ_DEADLINE:  # a dead row waits for a person
    return None
  n = {100: 0, 800: 0}
  maze_m = {100: 0, 800: 0}
  detail = []
  for i, row in enumerate(rows(hz['params'])):
    h = 800 if 'mgr_h800' in row else 100
    ok, mean = solved(run_dir(row, hz['id'], i), 4e6)
    n[h] += ok
    maze_m[h] += ok and row[1].endswith('maze_m')
    detail.append(f'{row[3]} {row[1][-1]} h{h} {mean:.0f}{"*" if ok else ""}')
  pick = 800 if n[800] - n[100] >= 3 else 100
  log(f'DECISION horizon={pick} solved 100:{n[100]}/8 800:{n[800]}/8, '
      f'maze M 100:{maze_m[100]}/4 800:{maze_m[800]}/4 | ' + ', '.join(detail))
  return dict(horizon=pick, solved=n, maze_m=maze_m, detail=detail,
              maze_m_ok=bool(maze_m[pick]), when=str(NOW))


def submit_ours(dec, arrs):
  h = dec['horizon']
  jobs = [('mazem', 100, not dec['maze_m_ok']),
          ('mazelxl', 100, not dec['maze_m_ok']),
          ('rest', 250, False), ('atari', 500, False)]
  if h == 800:  # the older six tasks exist at horizon 100 only
    jobs.append(('old', 150, False))
  for what, nice, hold in jobs:
    mem = 180 if what == 'mazelxl' else 128 if what == 'mazem' else 120
    name = f'ours_{what}'
    if name in arrs:
      continue
    params = f'{FROZEN}/sbatch/break_ours{h}_{what}.txt'
    cmd = ['sbatch', '--parsable', '-J', f'fin-{name}', *PART['a100'],
           f'--mem={mem}G', '-t', '2-00:00:00', f'--nice={nice}',
           f'--array=0-{len(rows(params)) - 1}']
    if hold:
      cmd.append('--hold')
    aid = act(cmd + [f'{FROZEN}/sbatch/run_finals.sbatch'],
              dict(PARAMS=params))
    register(name, aid, params, mem, 'a100')
    log(f'SUBMIT {name} (horizon {h}) array {aid}{" HELD" if hold else ""}')
  if not dec['maze_m_ok']:
    log('ALERT no seed of the chosen arm solved Maze M: our ant maze rows are '
        'HELD until the cause is found (user: dig deeper, do not skip L/XL)')


def main():
  os.makedirs(STATE, exist_ok=True)
  lock = open(f'{STATE}/lock', 'w')
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    return
  arrs = arrays()
  tries = load('tries.json', {})
  dec = load('decision.json', None)
  status = {}
  for name, a in arrs.items():
    try:
      status[name] = check_array(name, a, tries)
    except Exception as e:  # one array must not block the others
      log(f'ERROR {name}: {e!r}')
    save('tries.json', tries)
  if dec is None and 'mhz' in status:
    dec = decide(arrs['mhz'], status['mhz'])
    if dec:
      save('decision.json', dec)
  if dec and not dec.get('submitted'):
    submit_ours(dec, arrs)
    dec['submitted'] = True
    if dec['maze_m_ok']:
      dec['ours_released'] = True
    save('decision.json', dec)
  # Director's own Maze L/XL rows wait for proof that Director can solve M.
  flags = load('flags.json', {})
  if 'og_mazem' in arrs and not flags.get('og_released'):
    a = arrs['og_mazem']
    ok = any(solved(run_dir(r, a['id'], i), 4e6)[0]
             for i, r in enumerate(rows(a['params'])))
    if ok or (dec and dec.get('maze_m_ok')):
      act(['scontrol', 'release', arrs['og_mazelxl']['id']])
      flags['og_released'] = True
      save('flags.json', flags)
      log('RELEASE og Maze L/XL')
  summary = ' | '.join(
      f'{n} {sum(v == "done" for v in s.values())}/{len(s)}'
      + (f' dead {sum(v == "dead" for v in s.values())}'
         if 'dead' in s.values() else '')
      for n, s in status.items())
  print(f'{NOW:%m-%d %H:%M} done: {summary}')
  if not DRY:
    with open(f'{STATE}/last_pass.txt', 'w') as f:
      f.write(f'{NOW:%F %H:%M} done: {summary}\n')


if __name__ == '__main__':
  main()
