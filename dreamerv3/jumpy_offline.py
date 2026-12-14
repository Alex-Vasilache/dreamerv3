"""Offline jump-model test (design writeup, "First test, before any RL").

Loads the replay and the 1-step world model (enc/dyn/dec/rew/con) of a finished
run, freezes them, and trains only the jump model on that fixed data. No
environment, no policy, no imagination. Metrics go to <logdir>/metrics.jsonl
with step = update count.

  python -m dreamerv3.jumpy_offline --logdir DIR --configs jumpy jrate1 joffline \
      --offline.data RUN_DIR [--offline.updates 30000]

RUN_DIR is a run directory with logdir/replay/*.npz and logdir/ckpt/.
"""

import json
import pathlib
import sys
import time
from functools import partial as bind

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

import elements  # noqa: E402
import embodied  # noqa: E402
import numpy as np  # noqa: E402
import ruamel.yaml as yaml  # noqa: E402

from . import main as M  # noqa: E402


def run(argv=None):
  configs = yaml.YAML(typ='safe').load(
      elements.Path(folder / 'configs.yaml').read())
  parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
  config = elements.Config(configs['defaults'])
  for name in parsed.configs:
    config = config.update(configs[name])
  config = elements.Flags(config).parse(other)
  off = config.offline
  logdir = elements.Path(config.logdir)
  logdir.mkdir()
  config.save(logdir / 'config.yaml')
  data = pathlib.Path(off.data) / 'logdir'

  agent = M.make_agent(config)
  ckdir = data / 'ckpt'
  name = (ckdir / 'latest').read_text().strip()
  print('Loading world model from', ckdir / name, 'regex', off.regex)
  elements.checkpoint.load(
      ckdir / name, dict(agent=bind(agent.load, regex=off.regex)))

  length = config.batch_length + config.replay_context
  replay = embodied.replay.Replay(
      length=length, capacity=int(config.replay.size),
      directory=logdir / 'replay_unused',
      chunksize=config.replay.chunksize)
  replay.load(directory=elements.Path(data / 'replay'))
  print('Replay items:', len(replay))
  stream = iter(agent.stream(M.make_stream(config, replay, 'train')))
  carry = agent.init_train(config.batch_size)

  out = open(logdir / 'metrics.jsonl', 'a')
  agg = elements.Agg()
  t0 = time.time()
  for i in range(1, int(off.updates) + 1):
    carry, _, mets = agent.train(carry, next(stream))
    agg.add(mets)
    if i % int(off.log_every) == 0:
      res = {k: float(np.asarray(v)) for k, v in agg.result().items()
             if np.asarray(v).size == 1}
      res['step'] = i
      res['fps'] = i / (time.time() - t0)
      out.write(json.dumps(res) + '\n')
      out.flush()
      keys = [k for k in res if k.startswith(('jump/', 'chain/'))][:6]
      print(i, {k: round(res[k], 4) for k in keys}, flush=True)
  out.close()
  print('done')


if __name__ == '__main__':
  run()
