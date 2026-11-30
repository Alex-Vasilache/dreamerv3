"""Build a frozen-worker start checkpoint: a trained run's params with the
manager replaced by a fresh init.

Takes ``--src`` (a checkpoint dir holding agent.pkl, e.g. a ckpt_milestones/<step>
folder) and ``--fresh`` (a step-0 logdir of the SAME config and the target seed),
copies every parameter from src, then overwrites the keys matching ``--regex``
(manager policy, critics, normalisers, slow targets, its optimizer state) with
the fresh ones, and writes ``--out``/agent.pkl + done, loadable with
``--run.from_checkpoint``. Offline because the in-run ``run.reset_regex`` path
trips ninjax (see tools/splice_reset.py).

Usage: python tools/make_frozen_worker_ckpt.py --src <ckptdir> --fresh <logdir> --out <dir>
"""
import argparse, pathlib, pickle, re

REGEX = r'^(manager_pol|mgr_|opt/state_ac)'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--src', required=True)
  ap.add_argument('--fresh', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--regex', default=REGEX)
  args = ap.parse_args()
  src = pickle.load(open(pathlib.Path(args.src) / 'agent.pkl', 'rb'))
  ck = pathlib.Path(args.fresh) / 'ckpt'
  fresh = pickle.load(open(
      ck / (ck / 'latest').read_text().strip() / 'agent.pkl', 'rb'))['params']
  assert set(fresh) == set(src['params']), (
      set(fresh) ^ set(src['params']))
  pattern = re.compile(args.regex)
  keys = sorted(k for k in src['params'] if pattern.search(k))
  assert keys, 'regex matches nothing'
  for k in keys:
    assert fresh[k].shape == src['params'][k].shape, k
    src['params'][k] = fresh[k]
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  pickle.dump(src, open(out / 'agent.pkl', 'wb'))
  (out / 'done').write_text('')
  (out / 'SOURCE.txt').write_text(
      f'src={args.src}\nfresh={args.fresh}\nregex={args.regex}\n'
      + '\n'.join(keys) + '\n')
  print(f'{out}: {len(keys)} manager keys fresh, '
        f'{len(src["params"]) - len(keys)} kept')


if __name__ == '__main__':
  main()
